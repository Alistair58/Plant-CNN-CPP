#include "profiler.hpp"

#if PROFILING


void Profiler::TimeStats::start(){
    startTime = Clock::now();
}

void Profiler::TimeStats::stop(){
    cumulativeTimeUs += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-startTime).count();
}

std::vector<Profiler::Stat> Profiler::TimeStats::output(uint32_t numUsages){
    double meanTimeTakenMs = (double)cumulativeTimeUs/numUsages/1000;
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3) << meanTimeTakenMs;  //3 decimal places
    return {{"Time taken (ms)",oss.str()}};
}


#ifdef __linux__

//Returns file descriptor for the event
long Profiler::CacheStats::perfEventOpen(perf_event_attr *attr,int groupFd){
    //Syscall for calling thread (pid=0), on any core (cpu=-1)
    return syscall(SYS_perf_event_open, attr, 0, -1, groupFd, 0UL);
}

void Profiler::CacheStats::start() {
    //Group events by the first
    for(int i=0;i<numMetrics;i++){
        perf_event_attr pEvent{0};
        pEvent.size = sizeof(pEvent);
        pEvent.type = metricFields[i].type;
        pEvent.config = metricFields[i].config;
        pEvent.exclude_kernel = 1;
        pEvent.exclude_hv = 1;
        pEvent.disabled = (i==0);
        pEvent.read_format = PERF_FORMAT_GROUP
          | PERF_FORMAT_TOTAL_TIME_ENABLED
          | PERF_FORMAT_TOTAL_TIME_RUNNING;
        fds[i] = (int)perfEventOpen(&pEvent, i==0 ? -1 : fds[0]);
        if(fds[i] < 0){
            throw std::runtime_error("Could not open cache stat "+std::to_string(i));
        }
    }
    //Reset and start all counters in the group
    ioctl(fds[0], PERF_EVENT_IOC_RESET,  PERF_IOC_FLAG_GROUP);
    ioctl(fds[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
}

void Profiler::CacheStats::stop() {
    struct { 
        uint64_t groupSize;
        uint64_t timeEnabledNs;
        uint64_t timeRunningNs;
        uint64_t values[numMetrics];
    } result;
    if(read(fds[0], &result, sizeof(result)) < (ssize_t)sizeof(result)){
        throw std::runtime_error("Could not open cache stats");
    }
    //If counters were time sliced, scale them up to time enabled
    double scale = result.timeRunningNs ? (double)result.timeEnabledNs/result.timeRunningNs:1.0;
    for(int i=0;i<numMetrics;i++){
        metrics[i] = (uint64_t)(result.values[i]*scale);
        close(fds[i]);
        fds[i] = -1;
    }
}

Profiler::CacheStats::~CacheStats(){
    //Close all events we opened
    for(int i=0;i<numMetrics;i++){
        if(fds[i]>=0) close(fds[i]);
    }
}

std::vector<Profiler::Stat> Profiler::CacheStats::output(uint32_t numUsages){
    //TODO handle divide by 0
    double ipc = metrics[1] / metrics[0];
    uint64_t l1Misses = metrics[2];
    uint64_t llMisses = metrics[3];
    uint64_t l1Accesses = metrics[4];
    uint64_t llAccesses = metrics[5];
    double l1Hits = (double)l1Accesses - (double)l1Misses;
    double llHits = (double)llAccesses - (double)llMisses;
    double l1HitRate = l1Hits / l1Accesses / numUsages;
    double llHitRate = llHits / llAccesses / numUsages;
    std::ostringstream ipcOss;
    ipcOss << std::fixed << std::setprecision(3) << ipc;  //3 decimal places
    std::ostringstream l1Oss;
    l1Oss << std::fixed << std::setprecision(3) << l1HitRate;  //3 decimal places
    std::ostringstream llOss;
    llOss << std::fixed << std::setprecision(3) << llHitRate;  //3 decimal places
    return {
        {"IPC",ipcOss.str()},
        {"L1 hit rate",l1Oss.str()},
        {"L3 hit rate",llOss.str()}
    };
}

#endif


Profiler::Profiler(size_t threadId, std::string name): _name(name), _threadId(threadId) {}

void Profiler::start() {
    if(this->inProgress){
        throw std::runtime_error("Timer cannot be reused if currently timing");
    }
    inProgress = true;
    tStats.start();
    #ifdef __linux__
        cStats.start();
    #endif
    numUsages++;
}

void Profiler::stop() {
    inProgress = false;
    tStats.stop();
    #ifdef __linux__
        cStats.stop();
    #endif
}

//Finds or creates a child with same thread as parent
Profiler *Profiler::child(std::string name){
    return child(_threadId,name);
}

//Finds or creates a child
Profiler *Profiler::child(size_t threadId,std::string name){
    if(!children.contains(threadId) || !children[threadId].contains(name)){
        children[threadId][name] = std::make_unique<Profiler>(threadId,name);
    }
    return children[threadId][name].get();
}

void Profiler::output(){
    //It needs a reference to recursively pass down
    std::string outputString = "";
    output(outputString,"");
}

void Profiler::output(std::string& result,std::string indentation){
    if(this->inProgress){
        throw std::runtime_error("Cannot output whilst in progress");
    }
    
    std::string indentColour = ANSI_COLOURS[indentation.length()%NUM_ANSI_COLOURS];

    result += "\n"+indentColour+indentation;
    // TODO tidy up
    std::vector<Stat> tStatsVals = tStats.output(numUsages);
    for(Stat& s:tStatsVals){
        result += s.name+": "+s.value+" ";
    }
    #ifdef __linux__
        std::vector<Stat> cStatsVals = cStats.output(numUsages);
        for(Stat& c:cStatsVals){
            result += c.name+": "+c.value+" ";
        }
    #endif
    result += ANSI_RESET;
    // TODO aggregate over threads
    for(auto& threadChildren:children){
        for(auto& child:threadChildren.second){
            child.second->output(result,indentation+"-");
        }
    }
    if(indentation.length()==0){
        std::cout << result << std::endl;
    }
}

#endif
