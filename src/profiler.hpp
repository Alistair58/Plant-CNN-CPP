#if PROFILING

#ifndef PROFILER_HPP
#define PROFILER_HPP
    

#include <vector>
#include <unordered_map>
#include <string>
#include <chrono>
#include <iostream>
#include <memory>
#include <iomanip>
#include <sstream>
#include <cstring>
#include "utils.hpp"
#include "globals.hpp"

// Cache stats is currently Linux-only
#ifdef __linux__
    #include <linux/perf_event.h>
    #include <sys/syscall.h>
    #include <sys/ioctl.h>
    #include <unistd.h>
#endif


using Clock = std::chrono::steady_clock;


//A profiler can only be used by a single thread
class Profiler{
    private:
        //The stats just store the aggregations
        //Profiler manages the external starting, stopping and counts
        struct Stat{
            std::string name;
            std::string value;
        };
        struct Stats{
            virtual void start() = 0;
            virtual void stop() = 0;
            virtual std::vector<Stat> output(uint32_t numUsages) = 0;
        };
        class TimeStats : public Stats {
            private:
                Clock::time_point startTime;
                uint64_t cumulativeTimeUs = 0;
            public:
                void start();
                void stop();
                std::vector<Stat> output(uint32_t numUsages);
        };

        #ifdef __linux__
             class CacheStats : public Stats {
                private:
                    //Returns file descriptor for the event
                    static long perfEventOpen(perf_event_attr *attr,int groupFd);
                    //Construct a metric config val from fields
                    static constexpr uint64_t cacheConfigVal(uint64_t id,uint64_t op,uint64_t res){
                        return id | (op << 8) | (res << 16);
                    }
                    static constexpr int numMetrics = 6;
                    struct MetricField { uint32_t type; uint64_t config; };
                    //TODO should be static
                    const MetricField metricFields[numMetrics] = {
                        {PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
                        {PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS},
                        {PERF_TYPE_HW_CACHE, cacheConfigVal(PERF_COUNT_HW_CACHE_L1D,
                    PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)},
                        {PERF_TYPE_HW_CACHE, cacheConfigVal(PERF_COUNT_HW_CACHE_LL,
                    PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)},
                        //Accesses, used to derive hits (hits = accesses - misses)
                        {PERF_TYPE_HW_CACHE, cacheConfigVal(PERF_COUNT_HW_CACHE_L1D,
                    PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_ACCESS)},
                        {PERF_TYPE_HW_CACHE, cacheConfigVal(PERF_COUNT_HW_CACHE_LL,
                    PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_ACCESS)},
                    };
                    uint64_t metrics[numMetrics];
                    int fds[numMetrics] = {-1,-1,-1,-1,-1,-1};                    
                public:
                    void start();
                    void stop();
                    ~CacheStats();
                    std::vector<Stat> output(uint32_t numUsages);
            };
            CacheStats cStats;
        #endif

        size_t _threadId;
        std::string _name;
        bool inProgress = false;
        size_t numUsages = 0;
        TimeStats tStats;
        // Children by thread and then name
        std::unordered_map<size_t,std::unordered_map<std::string,std::unique_ptr<Profiler>>> children;

    public:
        Profiler(size_t threadId, std::string name);

        void start();

        void stop();

        //Finds or creates a child with same thread as parent
        Profiler *child(std::string name);

        //Finds or creates a child
        Profiler *child(size_t threadId,std::string name);

        void output();

        void output(std::string& result,std::string indentation = "");

        
};

#endif
#endif