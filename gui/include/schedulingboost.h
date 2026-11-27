// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
//
// chiaki-ngx: OS scheduling hints for the threads that sit on the latency
// path (network receive + decode, controller feedback, render, pacing).
// Everything here is a no-op outside Windows.

#ifndef CHIAKI_SCHEDULINGBOOST_H
#define CHIAKI_SCHEDULINGBOOST_H

namespace SchedulingBoost {

// Once per process, before streaming:
//  - 1 ms system timer resolution, so the sub-millisecond waits used for
//    frame pacing do not round up to the 15.6 ms default tick
//  - opt out of Windows 11 EcoQoS power throttling, which otherwise slows
//    the process on battery (handhelds) and lets Windows ignore the timer
//    resolution request
//  - boost the chiaki library's network and controller threads (see below)
void initProcess();

// Register the calling thread with the Multimedia Class Scheduler Service
// ("Games" task), so Windows schedules it ahead of background work.
void boostCurrentThread();

}

#endif // CHIAKI_SCHEDULINGBOOST_H
