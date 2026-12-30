#include "pc.hpp"

#include "system.hpp"

#include <windows.h>
#include <winioctl.h>
#include <intrin.h>
#include <shobjidl.h>

#include <cstdio>
#include <cstring>
#include <filesystem>

namespace llapis {

namespace {

constexpr double kGiB = 1ull << 30;
// RTX 20 and CUDA 13: the oldest that this CUDA Toolkit supports
constexpr int kCompute = 75, kDriver = 13;

/// nvml.dll, for the first card.
class Nvml {
public:
    Nvml() : dll_(LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
        if (call("nvmlInit_v2") != 0 || call("nvmlDeviceGetHandleByIndex_v2", 0u, &card_) != 0)
            card_ = nullptr;
    }
    bool driver() const { return dll_ != nullptr; }
    void* card() const { return card_; }
    /// Calls the function; -1 if it does not exist.
    template <class... A>
    int call(const char* name, A... a) const {
        const auto f = dll_ ? (int (*)(A...))(void*) GetProcAddress(dll_, name) : nullptr;
        return f ? f(a...) : -1;
    }

private:
    HMODULE dll_;
    void* card_ = nullptr;
};

const Nvml& nvml() {
    static const Nvml n;
    return n;
}

template <class... A>
std::string text(const char* format, A... a) {
    char b[512];
    std::snprintf(b, sizeof b, format, a...);
    return b;
}

std::string cpu_name() {
    int r[12] = {};
    for (int i = 0; i < 3; ++i) __cpuid(r + 4 * i, 0x80000002 + i);
    char b[49] = {};
    std::memcpy(b, r, 48);
    std::string s = b;
    s.erase(s.find_last_not_of(' ') + 1);
    return s;
}

}  // namespace

Memory ram() {
    MEMORYSTATUSEX m{};
    m.dwLength = sizeof m;
    if (!GlobalMemoryStatusEx(&m)) return {};
    return {(double) (m.ullTotalPhys - m.ullAvailPhys) / kGiB, (double) m.ullTotalPhys / kGiB};
}

Memory vram() {
    struct {
        unsigned long long total, free, used;
    } i{};
    if (nvml().card() == nullptr ||
        nvml().call("nvmlDeviceGetMemoryInfo", nvml().card(), (void*) &i) != 0)
        return {};
    return {(double) i.used / kGiB, (double) i.total / kGiB};
}

std::vector<Finding> check_pc() {
    std::vector<Finding> all;
    const auto add = [&](Finding::Kind kind, std::string what, const char* advice) {
        all.push_back({kind, std::move(what), kind == Finding::kGood ? "" : advice});
    };
    if (nvml().card() == nullptr) {
        add(Finding::kNo,
            nvml().driver() ? "NVIDIA's driver finds no card" : "There is no NVIDIA driver",
            "The engine needs an NVIDIA card, RTX 20 or newer, and its driver: "
            "https://www.nvidia.com/drivers");
    } else {
        char name[96] = "?", driver[80] = "?";
        int major = 0, minor = 0, cuda = 0;
        nvml().call("nvmlDeviceGetName", nvml().card(), (char*) name, 96u);
        nvml().call("nvmlSystemGetDriverVersion", (char*) driver, 80u);
        nvml().call("nvmlDeviceGetCudaComputeCapability", nvml().card(), &major, &minor);
        nvml().call("nvmlSystemGetCudaDriverVersion_v2", &cuda);
        add(10 * major + minor >= kCompute ? Finding::kGood : Finding::kNo,
            text("%s, %.0f GB", name, vram().total),
            "This card is too old for CUDA 13: an RTX 20 or newer is needed.");
        add(cuda / 1000 >= kDriver ? Finding::kGood : Finding::kNo, text("Driver %s", driver),
            "CUDA 13 is needed: update the driver, https://www.nvidia.com/drivers");
    }
    const HMODULE blas = LoadLibraryExA(LLAPIS_DELAYED_BLAS, nullptr, LOAD_LIBRARY_AS_DATAFILE);
    if (blas == nullptr)
        add(Finding::kNo, LLAPIS_DELAYED_BLAS " is not found",
            "It comes with the CUDA Toolkit, https://developer.nvidia.com/cuda-downloads, or with "
            "the program's own release.");
    else
        FreeLibrary(blas);
    add(IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE) ? Finding::kGood : Finding::kNo,
        cpu_name(), "The engine needs a CPU with AVX2.");
    if (const size_t cores = processor().size(); cores < 6)
        add(Finding::kSlow, text("%d cores", (int) cores),
            "The engine wants six: with fewer its threads are in each other's way, and it is "
            "slower.");
    ULONGLONG installed = 0;  // KB
    if (!GetPhysicallyInstalledSystemMemory(&installed))
        installed = (ULONGLONG) (ram().total * 1048576);
    add(installed >= 15ull << 20 ? Finding::kGood : Finding::kSlow,
        text("%.0f GB of RAM", (double) installed / 1048576),
        "The engine is made for 16 GB or more: it will be slow, or not start.");
    return all;
}

Finding check_drive(const std::string& folder) {
    char root[MAX_PATH] = "", volume[64] = "";
    STORAGE_BUS_TYPE bus = BusTypeUnknown;
    if (GetVolumePathNameA(std::filesystem::absolute(folder).string().c_str(), root, MAX_PATH) &&
        GetVolumeNameForVolumeMountPointA(root, volume, sizeof volume)) {
        // without its final \ this is the volume, not its root folder
        volume[std::strlen(volume) - 1] = 0;
        const HANDLE h = CreateFileA(volume, 0, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                     OPEN_EXISTING, 0, nullptr);
        STORAGE_PROPERTY_QUERY q{StorageDeviceProperty, PropertyStandardQuery, {}};
        STORAGE_DEVICE_DESCRIPTOR d{};
        DWORD n;
        if (h != INVALID_HANDLE_VALUE && DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q,
                                                         sizeof q, &d, sizeof d, &n, nullptr))
            bus = d.BusType;
        if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    }
    // Intel's driver reports an NVMe drive as RAID
    if (bus == BusTypeNvme || bus == BusTypeRAID)
        return {Finding::kGood, text("Drive %s NVMe", root), ""};
    return {Finding::kSlow, text("Drive %s is not an NVMe one", root),
            "The engine reads the model from it at every word: it will be very slow. Move the "
            "model to an NVMe drive inside the PC."};
}

std::string ask_folder(const std::string& title) {
    std::string chosen;
    if (FAILED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE)))
        return chosen;
    // Windows opens the windows of a background program behind the others. Owned by a window that
    // is always on top, this one can be seen.
    const HWND over =
        CreateWindowExW(WS_EX_TOPMOST | WS_EX_TOOLWINDOW, L"STATIC", L"LLapis", WS_POPUP,
                        GetSystemMetrics(SM_CXSCREEN) / 2, GetSystemMetrics(SM_CYSCREEN) / 3, 0, 0,
                        nullptr, nullptr, nullptr, nullptr);
    ShowWindow(over, SW_SHOW);
    SetForegroundWindow(over);
    IFileOpenDialog* window = nullptr;
    IShellItem* item = nullptr;
    PWSTR path = nullptr;
    wchar_t wide[256] = L"";
    MultiByteToWideChar(CP_UTF8, 0, title.c_str(), -1, wide, 256);
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER,
                                   IID_PPV_ARGS(&window))) &&
        SUCCEEDED(window->SetOptions(FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST)) &&
        SUCCEEDED(window->SetTitle(wide)) && SUCCEEDED(window->Show(over)) &&
        SUCCEEDED(window->GetResult(&item)) &&
        SUCCEEDED(item->GetDisplayName(SIGDN_FILESYSPATH, &path)))
        chosen = std::filesystem::path(path).string();
    CoTaskMemFree(path);
    if (item != nullptr) item->Release();
    if (window != nullptr) window->Release();
    DestroyWindow(over);
    CoUninitialize();
    return chosen;
}

}  // namespace llapis
