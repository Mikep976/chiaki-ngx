// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

#include "schedulingboost.h"

#include <chiaki/thread.h>

#ifdef _WIN32
#include <windows.h>

// Ask hybrid-graphics laptops (NVIDIA Optimus, AMD switchable graphics) to run
// chiaki on the discrete GPU, where the decoder, upscalers and frame
// generation are fastest. Read by the drivers from the executable's exports.
extern "C" {
__declspec(dllexport) DWORD NvOptimusEnablement = 1;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}

namespace {

// Resolved at runtime so neither MinGW nor MSVC builds need extra import libraries.
typedef UINT (WINAPI *TimeBeginPeriodFn)(UINT);
typedef BOOL (WINAPI *SetProcessInformationFn)(HANDLE, int, LPVOID, DWORD);
typedef HANDLE (WINAPI *AvSetMmThreadCharacteristicsWFn)(LPCWSTR, LPDWORD);

struct PowerThrottlingState
{
	ULONG Version;
	ULONG ControlMask;
	ULONG StateMask;
};

constexpr int kProcessPowerThrottling = 4;                  // PROCESS_INFORMATION_CLASS
constexpr ULONG kThrottlingCurrentVersion = 1;              // PROCESS_POWER_THROTTLING_CURRENT_VERSION
constexpr ULONG kThrottlingExecutionSpeed = 0x1;            // PROCESS_POWER_THROTTLING_EXECUTION_SPEED
constexpr ULONG kThrottlingIgnoreTimerResolution = 0x4;     // PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION

AvSetMmThreadCharacteristicsWFn resolveMmcss()
{
	static AvSetMmThreadCharacteristicsWFn fn = []() -> AvSetMmThreadCharacteristicsWFn {
		HMODULE avrt = LoadLibraryW(L"avrt.dll");
		return avrt ? reinterpret_cast<AvSetMmThreadCharacteristicsWFn>(
			reinterpret_cast<void *>(GetProcAddress(avrt, "AvSetMmThreadCharacteristicsW"))) : nullptr;
	}();
	return fn;
}

void libThreadStarted(ChiakiThreadName name, void *)
{
	switch (name) {
	case CHIAKI_THREAD_NAME_TAKION:        // receives and decodes video and audio
	case CHIAKI_THREAD_NAME_TAKION_SEND:
	case CHIAKI_THREAD_NAME_FEEDBACK:      // sends controller input
	case CHIAKI_THREAD_NAME_RUDP_SEND:
		SchedulingBoost::boostCurrentThread();
		break;
	default:
		break;
	}
}

}

void SchedulingBoost::initProcess()
{
	if (HMODULE winmm = LoadLibraryW(L"winmm.dll")) {
		auto timeBeginPeriodPtr = reinterpret_cast<TimeBeginPeriodFn>(
			reinterpret_cast<void *>(GetProcAddress(winmm, "timeBeginPeriod")));
		if (timeBeginPeriodPtr)
			timeBeginPeriodPtr(1);
	}

	auto setProcessInformation = reinterpret_cast<SetProcessInformationFn>(
		reinterpret_cast<void *>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetProcessInformation")));
	if (setProcessInformation) {
		// ControlMask set + StateMask clear = explicitly opt out.
		PowerThrottlingState state = {
			kThrottlingCurrentVersion,
			kThrottlingExecutionSpeed | kThrottlingIgnoreTimerResolution,
			0,
		};
		if (!setProcessInformation(GetCurrentProcess(), kProcessPowerThrottling, &state, sizeof(state))) {
			// Windows 10 before 1709 knows neither flag; older 11 builds may reject the timer flag alone.
			state.ControlMask = kThrottlingExecutionSpeed;
			setProcessInformation(GetCurrentProcess(), kProcessPowerThrottling, &state, sizeof(state));
		}
	}

	chiaki_thread_set_affinity_cb(libThreadStarted, nullptr);
}

void SchedulingBoost::boostCurrentThread()
{
	thread_local bool boosted = false;
	if (boosted)
		return;
	boosted = true;
	if (auto mmcss = resolveMmcss()) {
		DWORD task_index = 0;
		mmcss(L"Games", &task_index);
	}
}

#else

void SchedulingBoost::initProcess() {}
void SchedulingBoost::boostCurrentThread() {}

#endif
