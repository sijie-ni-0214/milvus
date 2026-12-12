// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "storage/AsyncLoadExecutor.h"

#include <chrono>
#include <future>
#include <thread>
#include <utility>

#ifdef __linux__
#include <sys/resource.h>
#endif

#include "common/EasyAssert.h"
#include "folly/ScopeGuard.h"
#include "folly/executors/CPUThreadPoolExecutor.h"
#include "folly/futures/Future.h"
#include "gtest/gtest.h"
#include "monitor/Monitor.h"

namespace milvus::storage {
namespace {

#ifdef __linux__
TEST(AsyncLoadExecutorTest, DefaultWorkersUseNice19ForBothPriorities) {
    const int caller_nice = getpriority(PRIO_PROCESS, 0);
    auto worker_nice = [](folly::Executor::KeepAlive<> executor) {
        std::promise<int> result;
        auto value = result.get_future();
        executor->add(
            [&]() { result.set_value(getpriority(PRIO_PROCESS, 0)); });
        return value.get();
    };
    for (const auto priority : {proto::common::LoadPriority::HIGH,
                                proto::common::LoadPriority::LOW}) {
        EXPECT_EQ(worker_nice(ResolveAsyncLoadExecutor({}, priority)), 19);
    }
    EXPECT_EQ(getpriority(PRIO_PROCESS, 0), caller_nice);

    folly::CPUThreadPoolExecutor custom(1);
    EXPECT_EQ(worker_nice(
                  ResolveAsyncLoadExecutor(folly::getKeepAliveToken(&custom),
                                           proto::common::LoadPriority::HIGH)),
              caller_nice);
}
#endif

TEST(AsyncLoadExecutorTest, ResizesExistingExecutorWithQueuedWork) {
    const int previous = GetAsyncLoadThreadPoolSize();
    auto restore =
        folly::makeGuard([&]() { SetAsyncLoadThreadPoolSize(previous); });
    SetAsyncLoadThreadPoolSize(1);
    auto executor =
        ResolveAsyncLoadExecutor({}, milvus::proto::common::LoadPriority::HIGH);
    std::promise<void> release;
    auto released = release.get_future().share();
    std::promise<void> first_started;
    std::promise<void> second_started;
    std::promise<void> first_done;
    std::promise<void> second_done;
    auto first_completion = first_done.get_future();
    auto second_completion = second_done.get_future();
    bool first_submitted = false;
    bool second_submitted = false;
    auto unblock = folly::makeGuard([&]() {
        release.set_value();
        if (first_submitted && first_completion.valid()) {
            first_completion.wait();
        }
        if (second_submitted && second_completion.valid()) {
            second_completion.wait();
        }
    });
    executor->add([&]() {
#ifdef __linux__
        EXPECT_EQ(getpriority(PRIO_PROCESS, 0), 19);
#endif
        first_started.set_value();
        released.wait();
        first_done.set_value();
    });
    first_submitted = true;
    EXPECT_EQ(first_started.get_future().wait_for(std::chrono::seconds(2)),
              std::future_status::ready);
    executor->add([&]() {
#ifdef __linux__
        EXPECT_EQ(getpriority(PRIO_PROCESS, 0), 19);
#endif
        second_started.set_value();
        released.wait();
        second_done.set_value();
    });
    second_submitted = true;
    auto second_start = second_started.get_future();
    EXPECT_EQ(second_start.wait_for(std::chrono::milliseconds(20)),
              std::future_status::timeout);

    SetAsyncLoadThreadPoolSize(2);
    EXPECT_EQ(GetAsyncLoadThreadPoolSize(), 2);
    EXPECT_EQ(second_start.wait_for(std::chrono::seconds(2)),
              std::future_status::ready);
    release.set_value();
    unblock.dismiss();
    first_completion.get();
    second_completion.get();

    SetAsyncLoadThreadPoolSize(1);
    EXPECT_EQ(GetAsyncLoadThreadPoolSize(), 1);
    // A keep-alive acquired before resizing still submits to the same pool.
    std::promise<void> after_resize;
    auto completion = after_resize.get_future();
    executor->add([&]() { after_resize.set_value(); });
    EXPECT_EQ(completion.wait_for(std::chrono::seconds(2)),
              std::future_status::ready);
    completion.get();
}

TEST(AsyncLoadExecutorTest, InvalidSizePreservesConfiguration) {
    const int previous = GetAsyncLoadThreadPoolSize();
    for (const int value : {0, -1}) {
        EXPECT_THROW(SetAsyncLoadThreadPoolSize(value), milvus::SegcoreError);
        EXPECT_EQ(GetAsyncLoadThreadPoolSize(), previous);
    }
}

TEST(AsyncLoadExecutorTest, ReportsBusyWorkersAndQueuedTasks) {
    using namespace milvus::monitor;
    auto restore = folly::makeGuard([previous = GetAsyncLoadThreadPoolSize()] {
        SetAsyncLoadThreadPoolSize(previous);
    });
    SetAsyncLoadThreadPoolSize(1);
    auto executor =
        ResolveAsyncLoadExecutor({}, proto::common::LoadPriority::HIGH);
    auto& active = internal_storage_pool_active_threads_async_load;
    auto& pending = internal_storage_pool_queue_depth_async_load;
    auto& queue_wait = internal_storage_pool_queue_duration_seconds_async_load;
    auto wait_for_counts = [&](int expected_active, int expected_pending) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            if (active.Value() == expected_active &&
                pending.Value() == expected_pending) {
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return false;
    };

    std::promise<void> started, release;
    auto gate = release.get_future().share();
    auto running = folly::via(executor.get(), [&started, gate] {
                       started.set_value();
                       gate.wait();
                   }).semi();
    auto unblock = folly::makeGuard([&] {
        release.set_value();
        running.wait();
    });
    ASSERT_EQ(started.get_future().wait_for(std::chrono::seconds(2)),
              std::future_status::ready);

    const auto before = queue_wait.Collect().histogram;
    auto queued = folly::via(executor.get(), [] {}).semi();
    EXPECT_TRUE(wait_for_counts(1, 1));
    EXPECT_EQ(queue_wait.Collect().histogram.sample_count, before.sample_count);

    unblock.dismiss();
    release.set_value();
    std::move(running).get();
    std::move(queued).get();
    const auto after = queue_wait.Collect().histogram;
    EXPECT_EQ(after.sample_count, before.sample_count + 1);
    EXPECT_GT(after.sample_sum, before.sample_sum);
    EXPECT_TRUE(wait_for_counts(0, 0));
}

}  // namespace
}  // namespace milvus::storage
