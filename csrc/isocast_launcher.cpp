#include <torch/extension.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace {

using CUresult = int;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
constexpr CUresult CUDA_SUCCESS_VAL = 0;
constexpr int CU_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8;

using cuModuleLoadData_t = CUresult (*)(CUmodule*, const void*);
using cuModuleGetFunction_t = CUresult (*)(CUfunction*, CUmodule, const char*);
using cuModuleUnload_t = CUresult (*)(CUmodule);
using cuFuncSetAttribute_t = CUresult (*)(CUfunction, int, int);
using cuLaunchKernel_t = CUresult (*)(
    CUfunction, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, CUstream, void**, void**);
using cuGetErrorString_t = CUresult (*)(CUresult, const char**);

struct DriverAPI {
    void* handle = nullptr;
    cuModuleLoadData_t moduleLoadData = nullptr;
    cuModuleGetFunction_t moduleGetFunction = nullptr;
    cuModuleUnload_t moduleUnload = nullptr;
    cuFuncSetAttribute_t funcSetAttribute = nullptr;
    cuLaunchKernel_t launchKernel = nullptr;
    cuGetErrorString_t getErrorString = nullptr;

    void init() {
        if (handle) return;
        handle = dlopen("libcuda.so.1", RTLD_LAZY);
        if (!handle) handle = dlopen("libcuda.so", RTLD_LAZY);
        if (!handle) throw std::runtime_error("Failed to dlopen libcuda.so.1");
        moduleLoadData = reinterpret_cast<cuModuleLoadData_t>(dlsym(handle, "cuModuleLoadData"));
        moduleGetFunction = reinterpret_cast<cuModuleGetFunction_t>(dlsym(handle, "cuModuleGetFunction"));
        moduleUnload = reinterpret_cast<cuModuleUnload_t>(dlsym(handle, "cuModuleUnload"));
        funcSetAttribute = reinterpret_cast<cuFuncSetAttribute_t>(dlsym(handle, "cuFuncSetAttribute"));
        launchKernel = reinterpret_cast<cuLaunchKernel_t>(dlsym(handle, "cuLaunchKernel"));
        getErrorString = reinterpret_cast<cuGetErrorString_t>(dlsym(handle, "cuGetErrorString"));
        if (!moduleLoadData || !moduleGetFunction || !launchKernel || !funcSetAttribute) {
            throw std::runtime_error("Failed to resolve CUDA driver symbols");
        }
    }

    void check(CUresult r, const char* msg) {
        if (r != CUDA_SUCCESS_VAL) {
            const char* es = "unknown";
            if (getErrorString) getErrorString(r, &es);
            throw std::runtime_error(std::string(msg) + ": " + (es ? es : "unknown") + " (" + std::to_string(r) + ")");
        }
    }
};

static DriverAPI g_drv;
static std::unordered_map<int, CUmodule> g_modules;
static std::unordered_map<std::string, CUfunction> g_funcs;

static CUfunction get_fn(int dev, const std::string& name) {
    std::string key = std::to_string(dev) + ":" + name;
    auto it = g_funcs.find(key);
    if (it == g_funcs.end()) {
        throw std::runtime_error("Kernel not loaded: " + key);
    }
    return it->second;
}

}  // namespace

void load_cubin(const std::string& cubin_bytes, int device_id) {
    g_drv.init();
    auto it = g_modules.find(device_id);
    if (it != g_modules.end()) {
        std::string pfx = std::to_string(device_id) + ":";
        for (auto fit = g_funcs.begin(); fit != g_funcs.end(); ) {
            if (fit->first.rfind(pfx, 0) == 0) fit = g_funcs.erase(fit);
            else ++fit;
        }
        g_drv.moduleUnload(it->second);
        g_modules.erase(it);
    }
    CUmodule mod = nullptr;
    g_drv.check(g_drv.moduleLoadData(&mod, cubin_bytes.data()), "cuModuleLoadData failed");
    g_modules[device_id] = mod;

    const char* names[] = {
        "pack_cells_v3_d64", "pack_cells_v3_d128", "pack_cells_v3_d256",
        "bisect_superblock_v3_d64", "bisect_superblock_v3_d128", "bisect_superblock_v3_d256",
        "pack_cells_v3_fused_d64", "pack_cells_v3_fused_d128", "pack_cells_v3_fused_d256",
        "finalize_vref_v3",
        "compute_sb0_gauge_v3_d64", "compute_sb0_gauge_v3_d128", "compute_sb0_gauge_v3_d256",
        "transform_exact_v3_d64", "transform_exact_v3_d128", "transform_exact_v3_d256",
        "pass1_v3_d64", "pass1_v3_d128", "pass1_v3_d256",
        "pass1_paged_v3_d64", "pass1_paged_v3_d128", "pass1_paged_v3_d256",
        "reduce_p1_v3",
        "pass2_v3_d64", "pass2_v3_d128", "pass2_v3_d256",
        "pass2_paged_v3_d64", "pass2_paged_v3_d128", "pass2_paged_v3_d256",
        "merge_v3_d64", "merge_v3_d128", "merge_v3_d256",
    };
    for (const char* nm : names) {
        CUfunction fn = nullptr;
        g_drv.check(g_drv.moduleGetFunction(&fn, mod, nm), (std::string("cuModuleGetFunction ") + nm).c_str());
        g_drv.check(
            g_drv.funcSetAttribute(fn, CU_FUNC_ATTR_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304),
            (std::string("cuFuncSetAttribute ") + nm).c_str());
        g_funcs[std::to_string(device_id) + ":" + nm] = fn;
    }
}

void launch_pack_v3(
    torch::Tensor k_cells,
    torch::Tensor v_cells,
    torch::Tensor plane_p1,
    torch::Tensor plane_mo,
    torch::Tensor plane_v,
    torch::Tensor s_V,
    torch::Tensor plane_k_lsb,
    torch::Tensor raw_stats,
    torch::Tensor v_tot2,
    torch::Tensor cell_stats,
    torch::Tensor prev_vref_sum,
    torch::Tensor out_vref_sum,
    int prev_sb_cnt,
    int cells_per_sb,
    int D,
    int64_t stream_ptr) {
    int dev = k_cells.get_device();
    CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_ptr));

    int B = (int)k_cells.size(0);
    int H_kv = (int)k_cells.size(1);
    int C = (int)k_cells.size(2);
    int BH = B * H_kv;
    int in_is_fp32 = (k_cells.scalar_type() == torch::kFloat32) ? 1 : 0;

    void* p_kc = k_cells.data_ptr();
    void* p_vc = v_cells.data_ptr();
    void* p_p1 = plane_p1.data_ptr();
    void* p_mo = plane_mo.data_ptr();
    void* p_pv = plane_v.data_ptr();
    void* p_sv = s_V.data_ptr();
    void* p_kl = plane_k_lsb.data_ptr();
    void* p_rs = raw_stats.data_ptr();
    void* p_vt = v_tot2.data_ptr();

    std::string nm = (D == 64) ? "pack_cells_v3_d64" : ((D == 128) ? "pack_cells_v3_d128" : "pack_cells_v3_d256");
    CUfunction fn_pack = get_fn(dev, nm);
    unsigned int smem_pack = (unsigned int)(32 * D * sizeof(float) + 2 * 32 * D * sizeof(uint8_t) + 256);

    void* args_pack[] = {
        &p_kc, &p_vc, &p_p1, &p_mo, &p_pv, &p_sv, &p_kl, &p_rs, &p_vt,
        &C, &in_is_fp32
    };
    g_drv.check(
        g_drv.launchKernel(fn_pack, (unsigned int)(BH * C), 1, 1, 32, 1, 1, smem_pack, stream, args_pack, nullptr),
        "launch pack_cells_v3");

    CUfunction fn_vref = get_fn(dev, "finalize_vref_v3");
    void* p_cs = cell_stats.data_ptr();
    void* p_pvsum = prev_vref_sum.data_ptr();
    void* p_ovsum = out_vref_sum.data_ptr();
    void* p_pt_null = nullptr;
    int H_kv_pack = (int)k_cells.size(1);
    int zero_int = 0;
    void* args_vref[] = {
        &p_rs, &p_vt, &p_cs, &p_pvsum, &p_ovsum, &p_pt_null,
        &H_kv_pack, &C, &cells_per_sb, &prev_sb_cnt, &zero_int, &zero_int
    };
    g_drv.check(
        g_drv.launchKernel(fn_vref, (unsigned int)BH, 1, 1, 256, 1, 1, 0, stream, args_vref, nullptr),
        "launch finalize_vref_v3");
}

void launch_bisect_and_pack_v3(
    torch::Tensor k_far,
    torch::Tensor v_far,
    c10::optional<torch::Tensor> lam_d,
    c10::optional<torch::Tensor> w_d,
    torch::Tensor ax_base,
    torch::Tensor signs,
    c10::optional<torch::Tensor> signs_k,
    torch::Tensor perm_buf,
    torch::Tensor plane_p1,
    torch::Tensor plane_mo,
    torch::Tensor plane_v,
    torch::Tensor s_V,
    torch::Tensor plane_k_lsb,
    torch::Tensor raw_stats,
    torch::Tensor v_tot2,
    torch::Tensor cell_stats,
    torch::Tensor prev_vref_sum,
    torch::Tensor out_vref_sum,
    c10::optional<torch::Tensor> page_table,
    int B, int H_kv, int num_sb,
    int k_b_str, int k_h_str, int k_t_str,
    int v_b_str, int v_h_str, int v_t_str,
    int prev_sb_cnt, int D, int stride_m, float lam_v,
    int max_pages, int page_off,
    int64_t stream_ptr) {
    int dev = k_far.get_device();
    CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_ptr));
    int BH = B * H_kv;
    int C = num_sb * 16;

    void* p_kf = k_far.data_ptr();
    void* p_vf = v_far.data_ptr();
    void* p_lm = (lam_d.has_value() && lam_d->defined()) ? lam_d->data_ptr() : nullptr;
    void* p_wd = (w_d.has_value() && w_d->defined()) ? w_d->data_ptr() : nullptr;
    void* p_ax = ax_base.data_ptr();
    void* p_pm = perm_buf.data_ptr();
    void* p_pt = (page_table.has_value() && page_table->defined()) ? page_table->data_ptr() : nullptr;

    std::string nm_b = (D == 64) ? "bisect_superblock_v3_d64" : ((D == 128) ? "bisect_superblock_v3_d128" : "bisect_superblock_v3_d256");
    CUfunction fn_bis = get_fn(dev, nm_b);
    int nw_bis = (D == 64 || D == 128) ? 16 : 8;
    unsigned int smem_bis = (unsigned int)(((nw_bis * 2 + 19) * D + 512 + 2 * nw_bis) * sizeof(float) + 512 * sizeof(uint16_t));
    // L2 working-set guard: each super-block reads 256 KB (D=128) across 13 passes.
    // For <= 376 super-blocks (<= 32K B=1), 2 CTAs/SM completes in 1 wave; for > 376 (>= 64K),
    // capping to 1 CTA/SM via smem floor keeps the active super-block working set inside 128 MiB L2!
    if (D == 128 && (int64_t)BH * (int64_t)num_sb > 376) {
        smem_bis = std::max(smem_bis, 65536u);
    }
    void* args_bis[] = {
        &p_kf, &p_vf, &p_lm, &p_wd, &p_ax, &p_pm,
        &H_kv, &num_sb, &k_b_str, &k_h_str, &k_t_str, &v_b_str, &v_h_str, &v_t_str, &lam_v
    };
    g_drv.check(
        g_drv.launchKernel(fn_bis, (unsigned int)BH, (unsigned int)num_sb, 1, (unsigned int)(nw_bis * 32), 1, 1, smem_bis, stream, args_bis, nullptr),
        "launch bisect_superblock_v3");

    void* p_sg = signs.data_ptr();
    void* p_sk = (signs_k.has_value() && signs_k->defined()) ? signs_k->data_ptr() : nullptr;
    void* p_p1 = plane_p1.data_ptr();
    void* p_mo = plane_mo.data_ptr();
    void* p_pv = plane_v.data_ptr();
    void* p_sv = s_V.data_ptr();
    void* p_kl = plane_k_lsb.data_ptr();
    void* p_rs = raw_stats.data_ptr();
    void* p_vt = v_tot2.data_ptr();

    std::string nm_p = (D == 64) ? "pack_cells_v3_fused_d64" : ((D == 128) ? "pack_cells_v3_fused_d128" : "pack_cells_v3_fused_d256");
    CUfunction fn_pf = get_fn(dev, nm_p);
    unsigned int smem_pf = (unsigned int)(32 * D * sizeof(float) + 32 * D * sizeof(uint8_t) + 96 * sizeof(float));
    void* args_pf[] = {
        &p_kf, &p_vf, &p_pm, &p_sg, &p_sk, &p_pt,
        &p_p1, &p_mo, &p_pv, &p_sv, &p_kl, &p_rs, &p_vt,
        &H_kv, &C, &k_b_str, &k_h_str, &k_t_str, &v_b_str, &v_h_str, &v_t_str, &stride_m, &max_pages, &page_off
    };
    g_drv.check(
        g_drv.launchKernel(fn_pf, (unsigned int)(BH * C), 1, 1, 128, 1, 1, smem_pf, stream, args_pf, nullptr),
        "launch pack_cells_v3_fused");

    CUfunction fn_vref = get_fn(dev, "finalize_vref_v3");
    int cells_per_sb = 16;
    void* p_cs = cell_stats.data_ptr();
    void* p_pvsum = prev_vref_sum.data_ptr();
    void* p_ovsum = out_vref_sum.data_ptr();
    void* args_vref[] = {
        &p_rs, &p_vt, &p_cs, &p_pvsum, &p_ovsum, &p_pt,
        &H_kv, &C, &cells_per_sb, &prev_sb_cnt, &max_pages, &page_off
    };
    g_drv.check(
        g_drv.launchKernel(fn_vref, (unsigned int)BH, 1, 1, 256, 1, 1, 0, stream, args_vref, nullptr),
        "launch finalize_vref_v3");
}

void launch_compute_sb0_gauge_v3(
    torch::Tensor k_sb0,
    c10::optional<torch::Tensor> q_sb0,
    torch::Tensor signs,
    torch::Tensor lam_out,
    torch::Tensor sq_out,
    torch::Tensor sk_out,
    int B, int H_kv, int G, int SB, int D, int d_rot, int stride_m,
    int k_b_str, int k_h_str, int k_t_str,
    int q_b_str, int q_h_str, int q_t_str,
    int64_t stream_ptr) {
    int dev = k_sb0.get_device();
    CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_ptr));
    int BH = B * H_kv;
    void* p_k = k_sb0.data_ptr();
    void* p_q = (q_sb0.has_value() && q_sb0->defined()) ? q_sb0->data_ptr() : nullptr;
    void* p_sg = signs.data_ptr();
    void* p_lo = lam_out.data_ptr();
    void* p_sqo = sq_out.data_ptr();
    void* p_sko = sk_out.data_ptr();
    std::string nm = (D == 64) ? "compute_sb0_gauge_v3_d64" : ((D == 128) ? "compute_sb0_gauge_v3_d128" : "compute_sb0_gauge_v3_d256");
    CUfunction fn = get_fn(dev, nm);
    unsigned int smem = (unsigned int)(19 * D * sizeof(float));
    void* args[] = {
        &p_k, &p_q, &p_sg, &p_lo, &p_sqo, &p_sko,
        &H_kv, &G, &SB, &d_rot, &stride_m,
        &k_b_str, &k_h_str, &k_t_str, &q_b_str, &q_h_str, &q_t_str
    };
    g_drv.check(
        g_drv.launchKernel(fn, (unsigned int)BH, 1, 1, 512, 1, 1, smem, stream, args, nullptr),
        "launch compute_sb0_gauge_v3");
}

void launch_transform_exact_v3(
    torch::Tensor k_in,
    torch::Tensor v_in,
    torch::Tensor signs,
    c10::optional<torch::Tensor> signs_k,
    torch::Tensor k_out,
    torch::Tensor v_out,
    c10::optional<torch::Tensor> k_raw_out,
    c10::optional<torch::Tensor> v_raw_out,
    int B, int H_kv, int T_ex, int D, int stride_m,
    int k_b_str, int k_h_str, int k_t_str,
    int v_b_str, int v_h_str, int v_t_str,
    int out_tok_stride, int out_tok_off,
    int raw_tok_stride, int raw_tok_off,
    int64_t stream_ptr) {
    if (T_ex <= 0) return;
    int dev = k_in.get_device();
    CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_ptr));
    int BH = B * H_kv;
    int grid_y = (T_ex + 3) / 4;
    void* p_ki = k_in.data_ptr();
    void* p_vi = v_in.data_ptr();
    void* p_sg = signs.data_ptr();
    void* p_sk = (signs_k.has_value() && signs_k->defined()) ? signs_k->data_ptr() : nullptr;
    void* p_ko = k_out.data_ptr();
    void* p_vo = v_out.data_ptr();
    void* p_kro = (k_raw_out.has_value() && k_raw_out->defined()) ? k_raw_out->data_ptr() : nullptr;
    void* p_vro = (v_raw_out.has_value() && v_raw_out->defined()) ? v_raw_out->data_ptr() : nullptr;
    TORCH_CHECK((p_kro != nullptr) == (p_vro != nullptr),
                "launch_transform_exact_v3: k_raw_out and v_raw_out must be both provided or both null");
    std::string nm = (D == 64) ? "transform_exact_v3_d64" : ((D == 128) ? "transform_exact_v3_d128" : "transform_exact_v3_d256");
    CUfunction fn = get_fn(dev, nm);
    void* args[] = {
        &p_ki, &p_vi, &p_sg, &p_sk, &p_ko, &p_vo, &p_kro, &p_vro,
        &H_kv, &T_ex, &stride_m,
        &k_b_str, &k_h_str, &k_t_str, &v_b_str, &v_h_str, &v_t_str,
        &out_tok_stride, &out_tok_off, &raw_tok_stride, &raw_tok_off
    };
    g_drv.check(
        g_drv.launchKernel(fn, (unsigned int)BH, (unsigned int)grid_y, 1, 128, 1, 1, 0, stream, args, nullptr),
        "launch transform_exact_v3");
}

void launch_decode_v3(
    torch::Tensor q_raw,
    torch::Tensor k_ex,
    torch::Tensor v_ex,
    torch::Tensor plane_p1,
    torch::Tensor cell_stats,
    torch::Tensor plane_mo,
    torch::Tensor plane_v,
    torch::Tensor s_V,
    torch::Tensor plane_k_lsb,
    torch::Tensor signs,
    c10::optional<torch::Tensor> signs_q,
    c10::optional<torch::Tensor> signs_k,
    c10::optional<torch::Tensor> omega_rms,
    c10::optional<torch::Tensor> k_new_raw,
    c10::optional<torch::Tensor> v_new_raw,
    c10::optional<torch::Tensor> t_ex_dev,
    torch::Tensor ws_q_g,
    torch::Tensor ws_q_norm,
    torch::Tensor ws_m_chunk,
    torch::Tensor ws_l_chunk,
    torch::Tensor ws_u_chunk,
    torch::Tensor ws_m_ex,
    torch::Tensor ws_l_ex,
    torch::Tensor ws_o_ex,
    torch::Tensor ws_meta,
    torch::Tensor ws_q_u8,
    torch::Tensor ws_head_stats,
    torch::Tensor ws_head_om,
    torch::Tensor ws_l_acc,
    torch::Tensor ws_o_acc,
    torch::Tensor ws_tier_cnt,
    torch::Tensor out,
    c10::optional<torch::Tensor> out_lse,
    int B, int H_kv, int G, int D, int C, int T_ex, int k_ex_tok_stride,
    int M1, int M_far, int ex_start_split, int K_loc, int num_sms, int stride_m,
    float q_scale, float eps, float kappa_t2, float alpha_mo, float eps_mo_mult,
    int record_tiers,
    int64_t stream_ptr) {
    int dev = q_raw.get_device();
    CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_ptr));

    int BH = B * H_kv;
    void* p_q = q_raw.data_ptr();
    void* p_kex = k_ex.data_ptr();
    void* p_vex = v_ex.data_ptr();
    void* p_p1 = plane_p1.data_ptr();
    void* p_cs = cell_stats.data_ptr();
    void* p_mo = plane_mo.data_ptr();
    void* p_pv = plane_v.data_ptr();
    void* p_sv = s_V.data_ptr();
    void* p_kl = plane_k_lsb.data_ptr();
    void* p_signs = signs.data_ptr();
    void* p_sq = (signs_q.has_value() && signs_q->defined()) ? signs_q->data_ptr() : nullptr;
    void* p_sk = (signs_k.has_value() && signs_k->defined()) ? signs_k->data_ptr() : nullptr;
    void* p_om = (omega_rms.has_value() && omega_rms->defined()) ? omega_rms->data_ptr() : nullptr;
    void* p_knew = (k_new_raw.has_value() && k_new_raw->defined()) ? k_new_raw->data_ptr() : nullptr;
    void* p_vnew = (v_new_raw.has_value() && v_new_raw->defined()) ? v_new_raw->data_ptr() : nullptr;
    void* p_texd = (t_ex_dev.has_value() && t_ex_dev->defined()) ? t_ex_dev->data_ptr() : nullptr;

    void* p_qg = ws_q_g.data_ptr();
    void* p_qn = ws_q_norm.data_ptr();
    void* p_mc = ws_m_chunk.data_ptr();
    void* p_lc = ws_l_chunk.data_ptr();
    void* p_uc = ws_u_chunk.data_ptr();
    void* p_mex = ws_m_ex.data_ptr();
    void* p_lex = ws_l_ex.data_ptr();
    void* p_oex = ws_o_ex.data_ptr();
    void* p_meta = ws_meta.data_ptr();
    void* p_qu8 = ws_q_u8.data_ptr();
    void* p_hs = ws_head_stats.data_ptr();
    void* p_hom = ws_head_om.data_ptr();
    void* p_lacc = ws_l_acc.data_ptr();
    void* p_oacc = ws_o_acc.data_ptr();
    void* p_tcnt = ws_tier_cnt.data_ptr();
    void* p_out = out.data_ptr();
    void* p_lse = (out_lse.has_value() && out_lse->defined()) ? out_lse->data_ptr() : nullptr;

    std::string nm1 = (D == 64) ? "pass1_v3_d64" : ((D == 128) ? "pass1_v3_d128" : "pass1_v3_d256");
    std::string nm2 = (D == 64) ? "pass2_v3_d64" : ((D == 128) ? "pass2_v3_d128" : "pass2_v3_d256");
    std::string nm3 = (D == 64) ? "merge_v3_d64" : ((D == 128) ? "merge_v3_d128" : "merge_v3_d256");
    CUfunction fn1 = get_fn(dev, nm1);
    CUfunction fn15 = get_fn(dev, "reduce_p1_v3");
    CUfunction fn2 = get_fn(dev, nm2);
    CUfunction fn3 = get_fn(dev, nm3);

    int merge_heads = (D == 256) ? 2 : 4;
    unsigned int smem1 = (unsigned int)((8 * D + (merge_heads * 4) * D) * sizeof(float) + 1792);
    unsigned int smem2 = (unsigned int)(4 * D * sizeof(float) + 4 * 256 * sizeof(uint16_t));
    unsigned int smem3 = (unsigned int)((4 * D + 16) * sizeof(float));

    void* args1[] = {
        &p_q, &p_kex, &p_vex, &p_p1,
        &p_signs, &p_sq, &p_sk, &p_knew, &p_vnew, &p_texd,
        &p_qg, &p_qn, &p_mc, &p_lc, &p_uc, &p_mex, &p_lex, &p_oex,
        &p_meta, &p_qu8, &p_lacc, &p_oacc,
        &H_kv, &G, &C, &T_ex, &k_ex_tok_stride, &M1, &M_far, &ex_start_split, &K_loc, &stride_m, &q_scale
    };
    g_drv.check(
        g_drv.launchKernel(fn1, (unsigned int)BH, (unsigned int)M1, 1, 128, 1, 1, smem1, stream, args1, nullptr),
        "launch pass1_v3");

    void* args15[] = {
        &p_mc, &p_lc, &p_uc, &p_qn, &p_om, &p_hs, &p_hom,
        &H_kv, &G, &M1
    };
    unsigned int red_bx = (M1 <= 32) ? 32u : 256u;
    g_drv.check(
        g_drv.launchKernel(fn15, (unsigned int)BH, (unsigned int)G, 1, red_bx, 1, 1, 0, stream, args15, nullptr),
        "launch reduce_p1_v3");

    int M2_far = (C + 3) / 4;
    int p2_wave = (D == 256) ? (num_sms * 6) : (num_sms * 8);
    int M2, ex_start_p2;
    if (K_loc > 0 && BH * (M2_far + K_loc) <= p2_wave) {
        M2 = M2_far + K_loc;
        ex_start_p2 = M2_far;
    } else {
        M2 = std::max(1, std::max(M2_far, K_loc));
        ex_start_p2 = 0;
    }

    void* args2[] = {
        &p_p1, &p_cs, &p_mo, &p_pv, &p_sv, &p_kl,
        &p_qg, &p_hs, &p_hom, &p_mex, &p_lex, &p_oex,
        &p_meta, &p_qu8,
        &p_lacc, &p_oacc, &p_tcnt,
        &H_kv, &G, &C, &M2_far, &ex_start_p2, &K_loc,
        &eps, &kappa_t2, &alpha_mo, &eps_mo_mult, &record_tiers
    };
    g_drv.check(
        g_drv.launchKernel(fn2, (unsigned int)BH, (unsigned int)M2, 1, 128, 1, 1, smem2, stream, args2, nullptr),
        "launch pass2_v3");

    void* args3[] = {
        &p_lacc, &p_oacc, &p_hs, &p_signs, &p_out, &p_lse,
        &G, &stride_m
    };
    g_drv.check(
        g_drv.launchKernel(fn3, (unsigned int)BH, (unsigned int)G, 1, 128, 1, 1, smem3, stream, args3, nullptr),
        "launch merge_v3");
}

void launch_decode_paged_v3(
    torch::Tensor q_raw,
    torch::Tensor k_ex,
    torch::Tensor v_ex,
    torch::Tensor pool_p1,
    torch::Tensor pool_cs,
    torch::Tensor pool_mo,
    torch::Tensor pool_v,
    torch::Tensor pool_sv,
    torch::Tensor pool_kl,
    torch::Tensor page_table,
    torch::Tensor num_cells_per_req,
    torch::Tensor t_ex_per_req,
    c10::optional<torch::Tensor> k_ex_slot_ids,
    torch::Tensor signs,
    c10::optional<torch::Tensor> signs_q,
    c10::optional<torch::Tensor> signs_k,
    c10::optional<torch::Tensor> omega_rms,
    c10::optional<torch::Tensor> k_new_raw,
    c10::optional<torch::Tensor> v_new_raw,
    torch::Tensor ws_q_g,
    torch::Tensor ws_q_norm,
    torch::Tensor ws_m_chunk,
    torch::Tensor ws_l_chunk,
    torch::Tensor ws_u_chunk,
    torch::Tensor ws_m_ex,
    torch::Tensor ws_l_ex,
    torch::Tensor ws_o_ex,
    torch::Tensor ws_meta,
    torch::Tensor ws_q_u8,
    torch::Tensor ws_head_stats,
    torch::Tensor ws_head_om,
    torch::Tensor ws_l_acc,
    torch::Tensor ws_o_acc,
    torch::Tensor ws_tier_cnt,
    torch::Tensor out,
    c10::optional<torch::Tensor> out_lse,
    int B, int H_kv, int G, int D, int max_C, int max_pages, int T_ex_cap, int k_ex_tok_stride,
    int M1, int M_far, int ex_start_split, int K_loc, int num_sms, int stride_m,
    float q_scale, float eps, float kappa_t2, float alpha_mo, float eps_mo_mult,
    int record_tiers,
    int64_t stream_ptr) {
    int dev = q_raw.get_device();
    CUstream stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(stream_ptr));

    int BH = B * H_kv;
    int num_ex_slots = (int)k_ex.size(0);
    void* p_q = q_raw.data_ptr();
    void* p_kex = k_ex.data_ptr();
    void* p_vex = v_ex.data_ptr();
    void* p_p1 = pool_p1.data_ptr();
    void* p_cs = pool_cs.data_ptr();
    void* p_mo = pool_mo.data_ptr();
    void* p_pv = pool_v.data_ptr();
    void* p_sv = pool_sv.data_ptr();
    void* p_kl = pool_kl.data_ptr();
    void* p_pt = page_table.data_ptr();
    void* p_nc = num_cells_per_req.data_ptr();
    void* p_texd = t_ex_per_req.data_ptr();
    void* p_exsl = (k_ex_slot_ids.has_value() && k_ex_slot_ids->defined()) ? k_ex_slot_ids->data_ptr() : nullptr;
    void* p_signs = signs.data_ptr();
    void* p_sq = (signs_q.has_value() && signs_q->defined()) ? signs_q->data_ptr() : nullptr;
    void* p_sk = (signs_k.has_value() && signs_k->defined()) ? signs_k->data_ptr() : nullptr;
    void* p_om = (omega_rms.has_value() && omega_rms->defined()) ? omega_rms->data_ptr() : nullptr;
    void* p_knew = (k_new_raw.has_value() && k_new_raw->defined()) ? k_new_raw->data_ptr() : nullptr;
    void* p_vnew = (v_new_raw.has_value() && v_new_raw->defined()) ? v_new_raw->data_ptr() : nullptr;

    void* p_qg = ws_q_g.data_ptr();
    void* p_qn = ws_q_norm.data_ptr();
    void* p_mc = ws_m_chunk.data_ptr();
    void* p_lc = ws_l_chunk.data_ptr();
    void* p_uc = ws_u_chunk.data_ptr();
    void* p_mex = ws_m_ex.data_ptr();
    void* p_lex = ws_l_ex.data_ptr();
    void* p_oex = ws_o_ex.data_ptr();
    void* p_meta = ws_meta.data_ptr();
    void* p_qu8 = ws_q_u8.data_ptr();
    void* p_hs = ws_head_stats.data_ptr();
    void* p_hom = ws_head_om.data_ptr();
    void* p_lacc = ws_l_acc.data_ptr();
    void* p_oacc = ws_o_acc.data_ptr();
    void* p_tcnt = ws_tier_cnt.data_ptr();
    void* p_out = out.data_ptr();
    void* p_lse = (out_lse.has_value() && out_lse->defined()) ? out_lse->data_ptr() : nullptr;

    std::string nm1 = (D == 64) ? "pass1_paged_v3_d64" : ((D == 128) ? "pass1_paged_v3_d128" : "pass1_paged_v3_d256");
    std::string nm2 = (D == 64) ? "pass2_paged_v3_d64" : ((D == 128) ? "pass2_paged_v3_d128" : "pass2_paged_v3_d256");
    std::string nm3 = (D == 64) ? "merge_v3_d64" : ((D == 128) ? "merge_v3_d128" : "merge_v3_d256");
    CUfunction fn1 = get_fn(dev, nm1);
    CUfunction fn15 = get_fn(dev, "reduce_p1_v3");
    CUfunction fn2 = get_fn(dev, nm2);
    CUfunction fn3 = get_fn(dev, nm3);

    int merge_heads = (D == 256) ? 2 : 4;
    unsigned int smem1 = (unsigned int)((8 * D + (merge_heads * 4) * D) * sizeof(float) + 1792);
    unsigned int smem2 = (unsigned int)(4 * D * sizeof(float) + 4 * 256 * sizeof(uint16_t));
    unsigned int smem3 = (unsigned int)((4 * D + 16) * sizeof(float));

    void* args1[] = {
        &p_q, &p_kex, &p_vex, &p_p1,
        &p_signs, &p_sq, &p_sk, &p_knew, &p_vnew, &p_texd, &p_pt, &p_nc, &p_exsl,
        &p_qg, &p_qn, &p_mc, &p_lc, &p_uc, &p_mex, &p_lex, &p_oex,
        &p_meta, &p_qu8, &p_lacc, &p_oacc,
        &H_kv, &G, &max_C, &max_pages, &T_ex_cap, &k_ex_tok_stride, &num_ex_slots, &M1, &M_far, &ex_start_split, &K_loc, &stride_m, &q_scale
    };
    g_drv.check(
        g_drv.launchKernel(fn1, (unsigned int)BH, (unsigned int)M1, 1, 128, 1, 1, smem1, stream, args1, nullptr),
        "launch pass1_paged_v3");

    void* args15[] = {
        &p_mc, &p_lc, &p_uc, &p_qn, &p_om, &p_hs, &p_hom,
        &H_kv, &G, &M1
    };
    unsigned int red_bx = (M1 <= 32) ? 32u : 256u;
    g_drv.check(
        g_drv.launchKernel(fn15, (unsigned int)BH, (unsigned int)G, 1, red_bx, 1, 1, 0, stream, args15, nullptr),
        "launch reduce_p1_v3");

    int M2_far = (max_C + 3) / 4;
    int p2_wave = (D == 256) ? (num_sms * 6) : (num_sms * 8);
    int M2, ex_start_p2;
    if (K_loc > 0 && BH * (M2_far + K_loc) <= p2_wave) {
        M2 = M2_far + K_loc;
        ex_start_p2 = M2_far;
    } else {
        M2 = std::max(1, std::max(M2_far, K_loc));
        ex_start_p2 = 0;
    }

    void* args2[] = {
        &p_p1, &p_cs, &p_mo, &p_pv, &p_sv, &p_kl, &p_pt, &p_nc,
        &p_qg, &p_hs, &p_hom, &p_mex, &p_lex, &p_oex,
        &p_meta, &p_qu8,
        &p_lacc, &p_oacc, &p_tcnt,
        &H_kv, &G, &max_C, &max_pages, &M2_far, &ex_start_p2, &K_loc,
        &eps, &kappa_t2, &alpha_mo, &eps_mo_mult, &record_tiers
    };
    g_drv.check(
        g_drv.launchKernel(fn2, (unsigned int)BH, (unsigned int)M2, 1, 128, 1, 1, smem2, stream, args2, nullptr),
        "launch pass2_paged_v3");

    void* args3[] = {
        &p_lacc, &p_oacc, &p_hs, &p_signs, &p_out, &p_lse,
        &G, &stride_m
    };
    g_drv.check(
        g_drv.launchKernel(fn3, (unsigned int)BH, (unsigned int)G, 1, 128, 1, 1, smem3, stream, args3, nullptr),
        "launch merge_v3");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("load_cubin", &load_cubin, "Load sm_120 CUBIN into CUDA driver module");
    m.def("launch_pack_v3", &launch_pack_v3, "Launch IsoCast v3 cell packer + causal v_ref finalizer");
    m.def("launch_bisect_and_pack_v3", &launch_bisect_and_pack_v3, "Launch fused SM120 PCA bisection + 4-warp gauge/FWHT/packer");
    m.def("launch_compute_sb0_gauge_v3", &launch_compute_sb0_gauge_v3, "Launch fused SM120 SB0 dual gauge");
    m.def("launch_transform_exact_v3", &launch_transform_exact_v3, "Launch fused SM120 exact sink/tail FWHT");
    m.def("launch_decode_v3", &launch_decode_v3, "Launch IsoCast v3 4-kernel decode");
    m.def("launch_decode_paged_v3", &launch_decode_paged_v3, "Launch IsoCast v3 4-kernel paged ragged multi-request decode");
}
