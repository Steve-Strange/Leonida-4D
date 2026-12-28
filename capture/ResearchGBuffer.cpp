// ResearchGBuffer.cpp — Non-intrusive D3D12 + NVIDIA NGX Ray Reconstruction G-Buffer & Camera Matrix Dumper
// Loads alongside ViceHook.dll + ViceLua.asi in Darner (DARNER_MODS_DIR).
// Hooks _nvngx.dll!NVSDK_NGX_D3D12_EvaluateFeature via MinHook to capture pixel-locked:
//   - Output (Ray-Reconstructed HUD-less HDR RGB)
//   - Depth (+ Stencil plane if 2-plane format)
//   - GBuffer.Normals (+ Roughness)
//   - DLSS.Input.DiffuseAlbedo & DLSS.Input.SpecularAlbedo
//   - MotionVectors (2D Optical Flow)
//   - DLSSD.ScreenSpaceSubsurfaceScatteringGuide (Human Skin SSS Mask)
//   - WorldToViewMatrix, ViewToClipMatrix, Jitter, MV.Scale, Exposure
// Plus clean client-area window sRGB capture via PrintWindow for comparison.

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <atomic>
#include <string>
#include <vector>
#include <mutex>
#include <thread>
#include <fstream>
#include <sstream>
#include <filesystem>

#include "minhook/MinHook.h"

namespace fs = std::filesystem;

static const GUID kIID_ID3D12Device =
    {0x189819f1, 0x1db6, 0x4b57, {0xbe, 0x54, 0x18, 0x21, 0x33, 0x9b, 0x85, 0xf7}};
static const GUID kIID_ID3D12Resource =
    {0x696442be, 0xa72e, 0x4059, {0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad}};
static const GUID kIID_ID3D12GraphicsCommandList7 =
    {0xdd171223, 0x8b61, 0x4769, {0x90, 0xe3, 0x16, 0x0c, 0xcd, 0xe4, 0xe2, 0xc1}};

// MSVC COM ABI safe GetDesc (vtable slot 10 on ID3D12Resource: RCX=This, RDX=&desc)
static D3D12_RESOURCE_DESC GetResourceDescMsvc(ID3D12Resource* res) {
    D3D12_RESOURCE_DESC desc{};
    if (!res) return desc;
    void** vt = *reinterpret_cast<void***>(res);
    using Fn = D3D12_RESOURCE_DESC* (STDMETHODCALLTYPE*)(ID3D12Resource*, D3D12_RESOURCE_DESC*);
    reinterpret_cast<Fn>(vt[10])(res, &desc);
    return desc;
}

// NVIDIA NGX Parameter MSVC vtable helpers (verified against Darner dlss.rs & nvsdk_ngx_params.h)
static bool NgxOk(uint32_t r) { return (r & 0xFFF00000u) != 0xBAD00000u; }

static bool NgxGetPtr(const void* params, const char* name, void** out) {
    if (!params || !out) return false;
    *out = nullptr;
    void* const* vt = *reinterpret_cast<void* const* const*>(params);
    using Fn = uint32_t (*)(const void*, const char*, void**);
    return NgxOk(reinterpret_cast<Fn>(vt[8])(params, name, out)) && (*out != nullptr);
}
static bool NgxGetRes(const void* params, const char* name, ID3D12Resource** out) {
    if (!params || !out) return false;
    *out = nullptr;
    void* const* vt = *reinterpret_cast<void* const* const*>(params);
    using Fn = uint32_t (*)(const void*, const char*, ID3D12Resource**);
    return NgxOk(reinterpret_cast<Fn>(vt[9])(params, name, out)) && (*out != nullptr);
}
static bool NgxGetU32(const void* params, const char* name, uint32_t* out) {
    if (!params || !out) return false;
    *out = 0;
    void* const* vt = *reinterpret_cast<void* const* const*>(params);
    using Fn = uint32_t (*)(const void*, const char*, uint32_t*);
    return NgxOk(reinterpret_cast<Fn>(vt[12])(params, name, out));
}
static bool NgxGetF32(const void* params, const char* name, float* out) {
    if (!params || !out) return false;
    *out = 0.0f;
    void* const* vt = *reinterpret_cast<void* const* const*>(params);
    using Fn = uint32_t (*)(const void*, const char*, float*);
    return NgxOk(reinterpret_cast<Fn>(vt[14])(params, name, out));
}

// Logging
static std::mutex g_logMutex;
static fs::path g_ipcDir;
static fs::path g_logPath;

static void LogMsg(const char* fmt, ...) {
    char buf[2048];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);

    std::lock_guard<std::mutex> lk(g_logMutex);
    if (g_logPath.empty()) return;
    FILE* f = _wfopen(g_logPath.c_str(), L"a");
    if (f) {
        SYSTEMTIME st{};
        GetLocalTime(&st);
        fprintf(f, "[%02u:%02u:%02u.%03u] %s\n", st.wHour, st.wMinute, st.wSecond, st.wMilliseconds, buf);
        fclose(f);
    }
}

struct ReadbackItem {
    std::string name;
    ID3D12Resource* staging = nullptr;
    uint64_t stagingCapacity = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t dxgiFormat = 0;
    uint32_t rowPitch = 0;
    uint32_t rowBytes = 0;
    uint32_t numRows = 0;
    uint64_t totalBytes = 0;
    bool valid = false;
};

struct CaptureSlot {
    bool inFlight = false;
    uint64_t captureFrame = 0;
    uint64_t readyFrame = 0;
    uint64_t seqId = 0;
    std::string mode;
    std::string outDir;
    std::string prefix;

    bool hasWorldToView = false;
    bool hasViewToClip = false;
    float worldToView[16]{};
    float viewToClip[16]{};
    float jitterX = 0.0f, jitterY = 0.0f;
    float mvScaleX = 1.0f, mvScaleY = 1.0f;
    float preExposure = 1.0f;
    float frameTimeMs = 0.0f;
    uint32_t renderWidth = 0, renderHeight = 0;

    static constexpr int kMaxItems = 8;
    ReadbackItem items[kMaxItems];
    int itemCount = 0;
};

static constexpr int kRingSize = 2;
static CaptureSlot g_slots[kRingSize];
static std::mutex g_captureMutex;
static std::atomic<uint64_t> g_frameCount{0};
static std::atomic<bool> g_requestPending{false};
static std::atomic<bool> g_stopThreads{false};

struct PendingReq {
    uint64_t seqId = 0;
    std::string mode;
    std::string outDir;
    std::string prefix;
};
static PendingReq g_pendingReq;
static uint64_t g_lastHandledSeq = 0;

static void EnsureStaging(ID3D12Device* dev, ReadbackItem& item, uint64_t needBytes) {
    if (item.staging && item.stagingCapacity >= needBytes) return;
    if (item.staging) {
        item.staging->Release();
        item.staging = nullptr;
        item.stagingCapacity = 0;
    }
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Alignment = 0;
    rd.Width = needBytes;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.SampleDesc.Quality = 0;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = D3D12_RESOURCE_FLAG_NONE;

    HRESULT hr = dev->CreateCommittedResource(
        &hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST,
        nullptr, kIID_ID3D12Resource, reinterpret_cast<void**>(&item.staging));
    if (SUCCEEDED(hr) && item.staging) {
        item.stagingCapacity = needBytes;
    } else {
        LogMsg("ERR CreateCommittedResource(%s, %llu) hr=0x%08X", item.name.c_str(), (unsigned long long)needBytes, (unsigned)hr);
        item.staging = nullptr;
        item.stagingCapacity = 0;
    }
}

static void EmitEnhancedTexBarrier(
    ID3D12GraphicsCommandList7* list7,
    ID3D12Resource* res,
    D3D12_BARRIER_SYNC syncBefore,
    D3D12_BARRIER_SYNC syncAfter,
    D3D12_BARRIER_ACCESS accessBefore,
    D3D12_BARRIER_ACCESS accessAfter,
    D3D12_BARRIER_LAYOUT layoutBefore,
    D3D12_BARRIER_LAYOUT layoutAfter)
{
    D3D12_TEXTURE_BARRIER tb{};
    tb.SyncBefore = syncBefore;
    tb.SyncAfter = syncAfter;
    tb.AccessBefore = accessBefore;
    tb.AccessAfter = accessAfter;
    tb.LayoutBefore = layoutBefore;
    tb.LayoutAfter = layoutAfter;
    tb.pResource = res;
    tb.Subresources.IndexOrFirstMipLevel = 0xffffffffu;
    tb.Subresources.NumMipLevels = 0;
    tb.Subresources.FirstArraySlice = 0;
    tb.Subresources.NumArraySlices = 0;
    tb.Subresources.FirstPlane = 0;
    tb.Subresources.NumPlanes = 0;
    tb.Flags = D3D12_TEXTURE_BARRIER_FLAG_NONE;

    D3D12_BARRIER_GROUP grp{};
    grp.Type = D3D12_BARRIER_TYPE_TEXTURE;
    grp.NumBarriers = 1;
    grp.pTextureBarriers = &tb;
    list7->Barrier(1, &grp);
}

static bool RecordTextureReadback(
    ID3D12Device* dev,
    ID3D12GraphicsCommandList* cmdList,
    ID3D12GraphicsCommandList7* cmdList7,
    ID3D12Resource* srcRes,
    const char* name,
    UINT subresource,
    bool isOutputUav,
    ReadbackItem& item)
{
    item.name = name;
    item.valid = false;
    if (!srcRes || !dev || !cmdList) return false;

    D3D12_RESOURCE_DESC desc = GetResourceDescMsvc(srcRes);
    if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.Width == 0 || desc.Height == 0) {
        return false;
    }
    if (desc.SampleDesc.Count > 1) {
        return false;
    }

    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
    UINT numRows = 0;
    UINT64 rowBytes = 0;
    UINT64 totalBytes = 0;
    dev->GetCopyableFootprints(&desc, subresource, 1, 0, &fp, &numRows, &rowBytes, &totalBytes);
    if (totalBytes == 0 || numRows == 0 || rowBytes == 0) return false;

    EnsureStaging(dev, item, totalBytes);
    if (!item.staging) return false;

    if (cmdList7) {
        D3D12_BARRIER_ACCESS prevAcc = isOutputUav ? D3D12_BARRIER_ACCESS_UNORDERED_ACCESS : D3D12_BARRIER_ACCESS_COMMON;
        D3D12_BARRIER_LAYOUT prevLay = isOutputUav ? D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS : D3D12_BARRIER_LAYOUT_COMMON;
        EmitEnhancedTexBarrier(cmdList7, srcRes,
            D3D12_BARRIER_SYNC_ALL, D3D12_BARRIER_SYNC_COPY,
            prevAcc, D3D12_BARRIER_ACCESS_COPY_SOURCE,
            prevLay, D3D12_BARRIER_LAYOUT_COPY_SOURCE);
    } else {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = srcRes;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = isOutputUav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_COMMON;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
        cmdList->ResourceBarrier(1, &b);
    }

    D3D12_TEXTURE_COPY_LOCATION dstLoc{};
    dstLoc.pResource = item.staging;
    dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dstLoc.PlacedFootprint = fp;

    D3D12_TEXTURE_COPY_LOCATION srcLoc{};
    srcLoc.pResource = srcRes;
    srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    srcLoc.SubresourceIndex = subresource;

    cmdList->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);

    if (cmdList7) {
        D3D12_BARRIER_ACCESS prevAcc = isOutputUav ? D3D12_BARRIER_ACCESS_UNORDERED_ACCESS : D3D12_BARRIER_ACCESS_COMMON;
        D3D12_BARRIER_LAYOUT prevLay = isOutputUav ? D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS : D3D12_BARRIER_LAYOUT_COMMON;
        EmitEnhancedTexBarrier(cmdList7, srcRes,
            D3D12_BARRIER_SYNC_COPY, D3D12_BARRIER_SYNC_ALL,
            D3D12_BARRIER_ACCESS_COPY_SOURCE, prevAcc,
            D3D12_BARRIER_LAYOUT_COPY_SOURCE, prevLay);
    } else {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = srcRes;
        b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
        b.Transition.StateAfter = isOutputUav ? D3D12_RESOURCE_STATE_UNORDERED_ACCESS : D3D12_RESOURCE_STATE_COMMON;
        cmdList->ResourceBarrier(1, &b);
    }

    item.width = static_cast<uint32_t>(fp.Footprint.Width);
    item.height = static_cast<uint32_t>(fp.Footprint.Height);
    item.dxgiFormat = static_cast<uint32_t>(fp.Footprint.Format);
    item.rowPitch = fp.Footprint.RowPitch;
    item.rowBytes = static_cast<uint32_t>(rowBytes);
    item.numRows = numRows;
    item.totalBytes = totalBytes;
    item.valid = true;
    return true;
}

static bool HasStencilPlane(uint32_t fmt) {
    return fmt == DXGI_FORMAT_R32G8X24_TYPELESS ||
           fmt == DXGI_FORMAT_D32_FLOAT_S8X24_UINT ||
           fmt == DXGI_FORMAT_R24G8_TYPELESS ||
           fmt == DXGI_FORMAT_D24_UNORM_S8_UINT;
}

// Find main game window for PrintWindow SDR capture
struct FindWinCtx {
    DWORD pid;
    HWND best;
    int bestArea;
};
static BOOL CALLBACK EnumGameWinProc(HWND hwnd, LPARAM lp) {
    auto* ctx = reinterpret_cast<FindWinCtx*>(lp);
    DWORD wpid = 0;
    GetWindowThreadProcessId(hwnd, &wpid);
    if (wpid != ctx->pid) return TRUE;
    if (!IsWindowVisible(hwnd)) return TRUE;
    RECT rc{};
    if (!GetClientRect(hwnd, &rc)) return TRUE;
    int w = rc.right - rc.left;
    int h = rc.bottom - rc.top;
    if (w >= 640 && h >= 360 && (w * h > ctx->bestArea)) {
        ctx->best = hwnd;
        ctx->bestArea = w * h;
    }
    return TRUE;
}

static bool SaveWindowBmp(const fs::path& bmpPath, int& outW, int& outH) {
    outW = 0; outH = 0;
    FindWinCtx ctx{GetCurrentProcessId(), nullptr, 0};
    EnumWindows(EnumGameWinProc, reinterpret_cast<LPARAM>(&ctx));
    if (!ctx.best) return false;

    RECT rc{};
    if (!GetClientRect(ctx.best, &rc)) return false;
    int w = rc.right - rc.left;
    int h = rc.bottom - rc.top;
    if (w <= 0 || h <= 0) return false;

    HDC hdcWin = GetDC(ctx.best);
    if (!hdcWin) return false;
    HDC hdcMem = CreateCompatibleDC(hdcWin);
    BITMAPINFO bi{};
    bi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bi.bmiHeader.biWidth = w;
    bi.bmiHeader.biHeight = -h; // top-down
    bi.bmiHeader.biPlanes = 1;
    bi.bmiHeader.biBitCount = 24;
    bi.bmiHeader.biCompression = BI_RGB;

    void* bits = nullptr;
    HBITMAP hbm = CreateDIBSection(hdcWin, &bi, DIB_RGB_COLORS, &bits, nullptr, 0);
    if (!hbm || !bits) {
        DeleteDC(hdcMem);
        ReleaseDC(ctx.best, hdcWin);
        return false;
    }
    HGDIOBJ old = SelectObject(hdcMem, hbm);
    BOOL ok = PrintWindow(ctx.best, hdcMem, PW_CLIENTONLY | PW_RENDERFULLCONTENT);
    if (!ok) {
        ok = BitBlt(hdcMem, 0, 0, w, h, hdcWin, 0, 0, SRCCOPY);
    }

    bool wrote = false;
    if (ok) {
        int stride = ((w * 3 + 3) & ~3);
        uint32_t imgSize = static_cast<uint32_t>(stride * h);
        BITMAPFILEHEADER bfh{};
        bfh.bfType = 0x4D42;
        bfh.bfOffBits = sizeof(BITMAPFILEHEADER) + sizeof(BITMAPINFOHEADER);
        bfh.bfSize = bfh.bfOffBits + imgSize;

        BITMAPINFOHEADER bih = bi.bmiHeader;
        bih.biSizeImage = imgSize;

        FILE* f = _wfopen(bmpPath.c_str(), L"wb");
        if (f) {
            fwrite(&bfh, sizeof(bfh), 1, f);
            fwrite(&bih, sizeof(bih), 1, f);
            fwrite(bits, 1, imgSize, f);
            fclose(f);
            wrote = true;
            outW = w;
            outH = h;
        }
    }

    SelectObject(hdcMem, old);
    DeleteObject(hbm);
    DeleteDC(hdcMem);
    ReleaseDC(ctx.best, hdcWin);
    return wrote;
}

static void FlushCompletedSlot(CaptureSlot& slot) {
    fs::path outDir(slot.outDir);
    std::error_code ec;
    fs::create_directories(outDir, ec);

    // Copy Lua meta_latest.json -> <outDir>/<prefix>_meta.json if present
    fs::path metaSrc = g_ipcDir / "meta_latest.json";
    fs::path metaDst = outDir / (slot.prefix + "_meta.json");
    if (fs::exists(metaSrc, ec)) {
        fs::copy_file(metaSrc, metaDst, fs::copy_options::overwrite_existing, ec);
    }

    // Grab window SDR BMP for full mode
    int winW = 0, winH = 0;
    bool hasWinBmp = false;
    if (slot.mode == "full") {
        hasWinBmp = SaveWindowBmp(outDir / (slot.prefix + "_window.bmp"), winW, winH);
    }

    std::ostringstream js;
    js << "{\n";
    js << "  \"seq_id\": " << slot.seqId << ",\n";
    js << "  \"mode\": \"" << slot.mode << "\",\n";
    js << "  \"capture_frame\": " << slot.captureFrame << ",\n";
    js << "  \"render_width\": " << slot.renderWidth << ",\n";
    js << "  \"render_height\": " << slot.renderHeight << ",\n";
    js << "  \"jitter\": [" << slot.jitterX << ", " << slot.jitterY << "],\n";
    js << "  \"mv_scale\": [" << slot.mvScaleX << ", " << slot.mvScaleY << "],\n";
    js << "  \"pre_exposure\": " << slot.preExposure << ",\n";
    js << "  \"frame_time_ms\": " << slot.frameTimeMs << ",\n";
    js << "  \"window_bmp\": " << (hasWinBmp ? "true" : "false") << ",\n";
    js << "  \"window_size\": [" << winW << ", " << winH << "],\n";

    if (slot.hasWorldToView) {
        js << "  \"world_to_view\": [";
        for (int i = 0; i < 16; ++i) js << (i ? "," : "") << slot.worldToView[i];
        js << "],\n";
    } else {
        js << "  \"world_to_view\": null,\n";
    }
    if (slot.hasViewToClip) {
        js << "  \"view_to_clip\": [";
        for (int i = 0; i < 16; ++i) js << (i ? "," : "") << slot.viewToClip[i];
        js << "],\n";
    } else {
        js << "  \"view_to_clip\": null,\n";
    }

    js << "  \"buffers\": {\n";
    std::string bufList;
    bool firstBuf = true;
    for (int i = 0; i < slot.itemCount; ++i) {
        ReadbackItem& it = slot.items[i];
        if (!it.valid || !it.staging) continue;

        D3D12_RANGE readRange{0, static_cast<SIZE_T>(it.totalBytes)};
        void* mapped = nullptr;
        HRESULT hr = it.staging->Map(0, &readRange, &mapped);
        if (FAILED(hr) || !mapped) {
            LogMsg("ERR Map(%s) hr=0x%08X", it.name.c_str(), (unsigned)hr);
            continue;
        }

        fs::path binPath = outDir / (slot.prefix + "_" + it.name + ".bin");
        FILE* f = _wfopen(binPath.c_str(), L"wb");
        if (f) {
            const uint8_t* base = reinterpret_cast<const uint8_t*>(mapped);
            for (uint32_t r = 0; r < it.numRows; ++r) {
                fwrite(base + static_cast<size_t>(r) * it.rowPitch, 1, it.rowBytes, f);
            }
            fclose(f);
        }
        D3D12_RANGE writeRange{0, 0};
        it.staging->Unmap(0, &writeRange);

        if (!firstBuf) { js << ",\n"; bufList += ","; }
        firstBuf = false;
        bufList += it.name;
        js << "    \"" << it.name << "\": {"
           << "\"file\": \"" << slot.prefix << "_" << it.name << ".bin\", "
           << "\"width\": " << it.width << ", "
           << "\"height\": " << it.height << ", "
           << "\"dxgi_format\": " << it.dxgiFormat << ", "
           << "\"row_bytes\": " << it.rowBytes << ", "
           << "\"num_rows\": " << it.numRows << "}";
    }
    js << "\n  }\n}\n";

    fs::path gpuJsonPath = outDir / (slot.prefix + "_gpu.json");
    {
        std::ofstream ofs(gpuJsonPath, std::ios::binary | std::ios::trunc);
        ofs << js.str();
    }

    // Write ack atomically via temp file + rename
    fs::path ackTmp = g_ipcDir / "capture_ack.tmp";
    fs::path ackPath = g_ipcDir / "capture_ack.txt";
    {
        std::ofstream ofs(ackTmp, std::ios::binary | std::ios::trunc);
        ofs << slot.seqId << "|ok|" << slot.renderWidth << "x" << slot.renderHeight << "|" << bufList << "\n";
    }
    MoveFileExW(ackTmp.c_str(), ackPath.c_str(), MOVEFILE_REPLACE_EXISTING);

    LogMsg("DONE seq=%llu mode=%s prefix=%s bufs=[%s] win=%dx%d",
        (unsigned long long)slot.seqId, slot.mode.c_str(), slot.prefix.c_str(), bufList.c_str(), winW, winH);
}

// Original NGX EvaluateFeature trampoline
using PFN_EvaluateFeature = uint32_t (*)(ID3D12GraphicsCommandList*, const void*, const void*, const void*);
static PFN_EvaluateFeature g_origEvaluate = nullptr;

static uint32_t HookedEvaluateFeature(
    ID3D12GraphicsCommandList* pCmdList,
    const void* pFeatureHandle,
    const void* pParams,
    const void* pCallback)
{
    uint32_t ret = g_origEvaluate(pCmdList, pFeatureHandle, pParams, pCallback);
    if (!NgxOk(ret) || !pCmdList || !pParams) {
        return ret;
    }

    // Only treat calls with valid Depth + Output as primary DLSS/RR render frames
    ID3D12Resource* resOutput = nullptr;
    ID3D12Resource* resDepth = nullptr;
    if (!NgxGetRes(pParams, "Output", &resOutput) || !NgxGetRes(pParams, "Depth", &resDepth)) {
        return ret;
    }

    uint64_t frame = g_frameCount.fetch_add(1, std::memory_order_relaxed) + 1;
    if (frame == 1) {
        D3D12_RESOURCE_DESC od = GetResourceDescMsvc(resOutput);
        D3D12_RESOURCE_DESC dd = GetResourceDescMsvc(resDepth);
        ID3D12Resource* resNorm = nullptr;
        ID3D12Resource* resSkin = nullptr;
        NgxGetRes(pParams, "GBuffer.Normals", &resNorm);
        NgxGetRes(pParams, "DLSSD.ScreenSpaceSubsurfaceScatteringGuide", &resSkin);
        LogMsg("FIRST EvaluateFeature frame! Output=%llux%u fmt=%u | Depth=%llux%u fmt=%u | Normals=%d Skin=%d",
            (unsigned long long)od.Width, od.Height, (unsigned)od.Format,
            (unsigned long long)dd.Width, dd.Height, (unsigned)dd.Format,
            resNorm ? 1 : 0, resSkin ? 1 : 0);
    }

    if (!g_requestPending.load(std::memory_order_acquire)) {
        return ret;
    }

    std::lock_guard<std::mutex> lk(g_captureMutex);
    if (!g_requestPending.load(std::memory_order_relaxed)) {
        return ret;
    }

    // Find a free slot
    int slotIdx = -1;
    for (int i = 0; i < kRingSize; ++i) {
        if (!g_slots[i].inFlight) { slotIdx = i; break; }
    }
    if (slotIdx < 0) return ret; // wait for writer to finish

    ID3D12Device* dev = nullptr;
    if (FAILED(pCmdList->GetDevice(kIID_ID3D12Device, reinterpret_cast<void**>(&dev))) || !dev) {
        return ret;
    }
    ID3D12GraphicsCommandList7* list7 = nullptr;
    pCmdList->QueryInterface(kIID_ID3D12GraphicsCommandList7, reinterpret_cast<void**>(&list7));

    CaptureSlot& slot = g_slots[slotIdx];
    slot.seqId = g_pendingReq.seqId;
    slot.mode = g_pendingReq.mode;
    slot.outDir = g_pendingReq.outDir;
    slot.prefix = g_pendingReq.prefix;
    slot.captureFrame = frame;
    slot.readyFrame = frame + 4; // 4 frames later = GPU guaranteed finished
    slot.itemCount = 0;

    // Camera matrices & NGX params
    void* pW2V = nullptr;
    void* pV2C = nullptr;
    slot.hasWorldToView = NgxGetPtr(pParams, "WorldToViewMatrix", &pW2V);
    if (slot.hasWorldToView) memcpy(slot.worldToView, pW2V, sizeof(slot.worldToView));
    slot.hasViewToClip = NgxGetPtr(pParams, "ViewToClipMatrix", &pV2C);
    if (slot.hasViewToClip) memcpy(slot.viewToClip, pV2C, sizeof(slot.viewToClip));

    NgxGetF32(pParams, "Jitter.Offset.X", &slot.jitterX);
    NgxGetF32(pParams, "Jitter.Offset.Y", &slot.jitterY);
    NgxGetF32(pParams, "MV.Scale.X", &slot.mvScaleX);
    NgxGetF32(pParams, "MV.Scale.Y", &slot.mvScaleY);
    NgxGetF32(pParams, "DLSS.Pre.Exposure", &slot.preExposure);
    NgxGetF32(pParams, "FrameTimeDeltaInMsec", &slot.frameTimeMs);
    NgxGetU32(pParams, "DLSS.Render.Subrect.Dimensions.Width", &slot.renderWidth);
    NgxGetU32(pParams, "DLSS.Render.Subrect.Dimensions.Height", &slot.renderHeight);

    auto addTex = [&](ID3D12Resource* r, const char* nm, UINT subres, bool isUav) {
        if (!r || slot.itemCount >= CaptureSlot::kMaxItems) return;
        if (RecordTextureReadback(dev, pCmdList, list7, r, nm, subres, isUav, slot.items[slot.itemCount])) {
            slot.itemCount++;
        }
    };

    // Always capture Depth (+ Stencil if 2-plane) and Output
    addTex(resDepth, "depth", 0, false);
    D3D12_RESOURCE_DESC dd = GetResourceDescMsvc(resDepth);
    if (HasStencilPlane(static_cast<uint32_t>(dd.Format))) {
        addTex(resDepth, "stencil", 1, false);
    }
    addTex(resOutput, "output", 0, true);

    if (slot.mode == "full") {
        ID3D12Resource* r = nullptr;
        if (NgxGetRes(pParams, "GBuffer.Normals", &r)) addTex(r, "normals", 0, false);
        if (NgxGetRes(pParams, "DLSS.Input.DiffuseAlbedo", &r)) addTex(r, "albedo", 0, false);
        if (NgxGetRes(pParams, "DLSS.Input.SpecularAlbedo", &r)) addTex(r, "spec_albedo", 0, false);
        if (NgxGetRes(pParams, "MotionVectors", &r)) addTex(r, "mvec", 0, false);
        if (NgxGetRes(pParams, "DLSSD.ScreenSpaceSubsurfaceScatteringGuide", &r)) addTex(r, "skin", 0, false);
    }

    if (list7) list7->Release();
    dev->Release();

    slot.inFlight = true;
    g_requestPending.store(false, std::memory_order_release);
    return ret;
}

static void WorkerLoop() {
    LogMsg("WorkerLoop started. Waiting for _nvngx.dll...");
    bool hooked = false;

    while (!g_stopThreads.load(std::memory_order_relaxed)) {
        if (!hooked) {
            HMODULE hNgx = GetModuleHandleW(L"_nvngx.dll");
            if (hNgx) {
                void* pEval = reinterpret_cast<void*>(GetProcAddress(hNgx, "NVSDK_NGX_D3D12_EvaluateFeature"));
                if (pEval) {
                    MH_STATUS s1 = MH_Initialize();
                    MH_STATUS s2 = MH_CreateHook(pEval, reinterpret_cast<void*>(&HookedEvaluateFeature),
                                                 reinterpret_cast<void**>(&g_origEvaluate));
                    MH_STATUS s3 = MH_EnableHook(pEval);
                    LogMsg("Hooked _nvngx.dll!NVSDK_NGX_D3D12_EvaluateFeature @ %p (init=%d create=%d enable=%d)",
                        pEval, (int)s1, (int)s2, (int)s3);
                    if (s2 == MH_OK && s3 == MH_OK) {
                        hooked = true;
                        // Signal hook ready file
                        std::ofstream ofs(g_ipcDir / "gbuffer_ready.txt", std::ios::trunc);
                        ofs << "ready\n";
                    }
                }
            }
        }

        // 1. Flush any completed readback slots whose readyFrame has passed
        uint64_t nowFrame = g_frameCount.load(std::memory_order_relaxed);
        for (int i = 0; i < kRingSize; ++i) {
            bool doFlush = false;
            {
                std::lock_guard<std::mutex> lk(g_captureMutex);
                if (g_slots[i].inFlight && nowFrame >= g_slots[i].readyFrame) {
                    doFlush = true;
                }
            }
            if (doFlush) {
                FlushCompletedSlot(g_slots[i]);
                std::lock_guard<std::mutex> lk(g_captureMutex);
                g_slots[i].inFlight = false;
            }
        }

        // 2. Poll capture_req.txt if hooked and no capture currently pending/in-flight
        if (hooked && !g_requestPending.load(std::memory_order_relaxed)) {
            bool anyInFlight = false;
            {
                std::lock_guard<std::mutex> lk(g_captureMutex);
                for (int i = 0; i < kRingSize; ++i) if (g_slots[i].inFlight) anyInFlight = true;
            }
            if (!anyInFlight) {
                fs::path reqPath = g_ipcDir / "capture_req.txt";
                std::ifstream ifs(reqPath);
                std::string line;
                if (ifs && std::getline(ifs, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ')) line.pop_back();
                    // Format: seqId|mode|outDir|prefix
                    size_t p1 = line.find('|');
                    size_t p2 = (p1 != std::string::npos) ? line.find('|', p1 + 1) : std::string::npos;
                    size_t p3 = (p2 != std::string::npos) ? line.find('|', p2 + 1) : std::string::npos;
                    if (p1 != std::string::npos && p2 != std::string::npos && p3 != std::string::npos) {
                        uint64_t seq = strtoull(line.substr(0, p1).c_str(), nullptr, 10);
                        if (seq > g_lastHandledSeq) {
                            g_lastHandledSeq = seq;
                            std::lock_guard<std::mutex> lk(g_captureMutex);
                            g_pendingReq.seqId = seq;
                            g_pendingReq.mode = line.substr(p1 + 1, p2 - p1 - 1);
                            g_pendingReq.outDir = line.substr(p2 + 1, p3 - p2 - 1);
                            g_pendingReq.prefix = line.substr(p3 + 1);
                            g_requestPending.store(true, std::memory_order_release);
                        }
                    }
                }
            }
        }

        Sleep(8);
    }
}

static std::thread g_worker;

BOOL APIENTRY DllMain(HMODULE hModule, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hModule);
        wchar_t dllPath[MAX_PATH]{};
        GetModuleFileNameW(hModule, dllPath, MAX_PATH);
        fs::path modsDir = fs::path(dllPath).parent_path();
        g_ipcDir = modsDir / L"scripts" / L"research_capture";
        std::error_code ec;
        fs::create_directories(g_ipcDir, ec);
        g_logPath = g_ipcDir / L"gbuffer_hook.log";
        LogMsg("ResearchGBuffer.dll attached! ipcDir=%s", g_ipcDir.string().c_str());
        g_worker = std::thread(WorkerLoop);
        g_worker.detach();
    } else if (reason == DLL_PROCESS_DETACH) {
        g_stopThreads.store(true, std::memory_order_relaxed);
    }
    return TRUE;
}
