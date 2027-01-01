#define MMVQ_DEFINE_HOST_API
#include "mmvq-impl.cuh"

extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q1_0);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q1_0);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_TQ1_0);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_TQ2_0);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q2_0);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q2_0);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q4_0);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q4_0);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q4_1);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q4_1);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q5_0);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q5_0);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q5_1);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q5_1);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q8_0);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q8_0);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_MXFP4);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_MXFP4);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_NVFP4);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_NVFP4);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q2_K);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q2_K);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q3_K);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q3_K);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q4_K);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q4_K);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q5_K);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q5_K);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_Q6_K);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_Q6_K);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_IQ2_XXS);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_IQ2_XXS);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_IQ2_XS);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_IQ2_XS);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_IQ2_S);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_IQ2_S);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_IQ3_XXS);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_IQ3_XXS);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_IQ3_S);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_IQ3_S);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_IQ1_S);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_IQ1_S);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_IQ1_M);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_IQ1_M);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_IQ4_NL);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_IQ4_NL);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_IQ4_XS);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_IQ4_XS);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ2_S);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ2_S);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ2_SM);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ2_SM);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ2_M);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ2_M);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ2_L);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ2_L);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ3_S);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ3_S);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ3_SM);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ3_SM);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ3_M);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ3_M);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ3_L);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ3_L);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ4_S);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ4_S);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ4_SM);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ4_SM);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ4_M);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ4_M);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ4_L);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ4_L);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ5_S);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ5_S);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ5_SM);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ5_SM);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ5_M);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ5_M);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ5_L);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ5_L);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ6_S);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ6_S);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ6_SM);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ6_SM);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ6_M);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ6_M);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ6_L);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ6_L);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ7_S);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ7_S);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ7_SM);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ7_SM);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ7_M);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ7_M);
extern DECL_MMVQ_SWITCH_CASE(GGML_TYPE_ZNQ7_L);
extern DECL_MMVQ_GLU_Q8_1_CASE(GGML_TYPE_ZNQ7_L);

static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, void * dst,
        const ggml_type type_dst, const int ncols_x, const int nrows_x, const int ncols_dst, const int nrows_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ1_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_TQ2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ2_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ2_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ2_L:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ2_L>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ3_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ3_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ3_L:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ3_L>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ4_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ4_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ4_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ4_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ4_L:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ4_L>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ5_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ5_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ5_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ5_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ5_L:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ5_L>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ6_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ6_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ6_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ6_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ6_L:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ6_L>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ7_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ7_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ7_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ7_M>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ7_L:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ7_L>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ2_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ2_SM:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ2_SM>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ3_SM:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ3_SM>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ4_SM:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ4_SM>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ5_SM:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ5_SM>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ6_SM:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ6_SM>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_ZNQ7_SM:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_ZNQ7_SM>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_x, ncols_dst, nrows_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

template <ggml_type type>
static __device__ __forceinline__ float mmvq_glu_dot(
        const void * w, const block_q8_1 * x, const int K) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t dot = get_vec_dot_q_cuda(type);

    const int lane = threadIdx.x;
    float sum = 0.0f;
    for (int ib = lane / (qi/vdr); ib < K/qk; ib += vdr*warp_size/qi) {
        sum += dot(w, x + ib*(qk/QK8_1), ib, vdr*(lane % (qi/vdr)));
    }
    return sum;
}

template <typename T>
static __device__ __forceinline__ float mmvq_glu_dot_f(
        const void * weights, const float * x, const block_q8_1 * xq, const int K) {
    const T * w = (const T *) weights;
    float sum = 0.0f;
    for (int k = threadIdx.x; k < K; k += ggml_cuda_get_physical_warp_size()) {
        const float value = x ? x[k] : __low2float(xq[k/QK8_1].ds)*xq[k/QK8_1].qs[k % QK8_1];
        sum += ggml_cuda_cast<float>(w[k])*value;
    }
    return sum;
}

// Dispatch once per row, outside the dot-product loop. Gate and up need not share a decoder.
static __device__ __forceinline__ float mmvq_glu_dot(
        ggml_type type, const void * w, const float * x, const block_q8_1 * xq, const int K) {
    switch (type) {
        case GGML_TYPE_F32:  return mmvq_glu_dot_f<float>(w, x, xq, K);
        case GGML_TYPE_F16:  return mmvq_glu_dot_f<half>(w, x, xq, K);
        case GGML_TYPE_BF16: return mmvq_glu_dot_f<nv_bfloat16>(w, x, xq, K);
        case GGML_TYPE_Q1_0: return mmvq_glu_dot<GGML_TYPE_Q1_0>(w, xq, K);
        case GGML_TYPE_Q2_0: return mmvq_glu_dot<GGML_TYPE_Q2_0>(w, xq, K);
        case GGML_TYPE_Q4_0: return mmvq_glu_dot<GGML_TYPE_Q4_0>(w, xq, K);
        case GGML_TYPE_Q4_1: return mmvq_glu_dot<GGML_TYPE_Q4_1>(w, xq, K);
        case GGML_TYPE_Q5_0: return mmvq_glu_dot<GGML_TYPE_Q5_0>(w, xq, K);
        case GGML_TYPE_Q5_1: return mmvq_glu_dot<GGML_TYPE_Q5_1>(w, xq, K);
        case GGML_TYPE_Q8_0: return mmvq_glu_dot<GGML_TYPE_Q8_0>(w, xq, K);
        case GGML_TYPE_MXFP4: return mmvq_glu_dot<GGML_TYPE_MXFP4>(w, xq, K);
        case GGML_TYPE_NVFP4: return mmvq_glu_dot<GGML_TYPE_NVFP4>(w, xq, K);
        case GGML_TYPE_Q2_K: return mmvq_glu_dot<GGML_TYPE_Q2_K>(w, xq, K);
        case GGML_TYPE_Q3_K: return mmvq_glu_dot<GGML_TYPE_Q3_K>(w, xq, K);
        case GGML_TYPE_Q4_K: return mmvq_glu_dot<GGML_TYPE_Q4_K>(w, xq, K);
        case GGML_TYPE_Q5_K: return mmvq_glu_dot<GGML_TYPE_Q5_K>(w, xq, K);
        case GGML_TYPE_Q6_K: return mmvq_glu_dot<GGML_TYPE_Q6_K>(w, xq, K);
        case GGML_TYPE_IQ2_XXS: return mmvq_glu_dot<GGML_TYPE_IQ2_XXS>(w, xq, K);
        case GGML_TYPE_IQ2_XS: return mmvq_glu_dot<GGML_TYPE_IQ2_XS>(w, xq, K);
        case GGML_TYPE_IQ2_S: return mmvq_glu_dot<GGML_TYPE_IQ2_S>(w, xq, K);
        case GGML_TYPE_IQ3_XXS: return mmvq_glu_dot<GGML_TYPE_IQ3_XXS>(w, xq, K);
        case GGML_TYPE_IQ1_S: return mmvq_glu_dot<GGML_TYPE_IQ1_S>(w, xq, K);
        case GGML_TYPE_IQ1_M: return mmvq_glu_dot<GGML_TYPE_IQ1_M>(w, xq, K);
        case GGML_TYPE_ZNQ2_M: return mmvq_glu_dot<GGML_TYPE_ZNQ2_M>(w, xq, K);
        case GGML_TYPE_ZNQ2_L: return mmvq_glu_dot<GGML_TYPE_ZNQ2_L>(w, xq, K);
        case GGML_TYPE_ZNQ3_S: return mmvq_glu_dot<GGML_TYPE_ZNQ3_S>(w, xq, K);
        case GGML_TYPE_ZNQ3_M: return mmvq_glu_dot<GGML_TYPE_ZNQ3_M>(w, xq, K);
        case GGML_TYPE_ZNQ3_L: return mmvq_glu_dot<GGML_TYPE_ZNQ3_L>(w, xq, K);
        case GGML_TYPE_ZNQ4_S: return mmvq_glu_dot<GGML_TYPE_ZNQ4_S>(w, xq, K);
        case GGML_TYPE_ZNQ4_M: return mmvq_glu_dot<GGML_TYPE_ZNQ4_M>(w, xq, K);
        case GGML_TYPE_ZNQ4_L: return mmvq_glu_dot<GGML_TYPE_ZNQ4_L>(w, xq, K);
        case GGML_TYPE_ZNQ5_S: return mmvq_glu_dot<GGML_TYPE_ZNQ5_S>(w, xq, K);
        case GGML_TYPE_ZNQ5_M: return mmvq_glu_dot<GGML_TYPE_ZNQ5_M>(w, xq, K);
        case GGML_TYPE_ZNQ5_L: return mmvq_glu_dot<GGML_TYPE_ZNQ5_L>(w, xq, K);
        case GGML_TYPE_ZNQ6_S: return mmvq_glu_dot<GGML_TYPE_ZNQ6_S>(w, xq, K);
        case GGML_TYPE_ZNQ6_M: return mmvq_glu_dot<GGML_TYPE_ZNQ6_M>(w, xq, K);
        case GGML_TYPE_ZNQ6_L: return mmvq_glu_dot<GGML_TYPE_ZNQ6_L>(w, xq, K);
        case GGML_TYPE_ZNQ7_S: return mmvq_glu_dot<GGML_TYPE_ZNQ7_S>(w, xq, K);
        case GGML_TYPE_ZNQ7_M: return mmvq_glu_dot<GGML_TYPE_ZNQ7_M>(w, xq, K);
        case GGML_TYPE_ZNQ7_L: return mmvq_glu_dot<GGML_TYPE_ZNQ7_L>(w, xq, K);
        case GGML_TYPE_ZNQ2_S: return mmvq_glu_dot<GGML_TYPE_ZNQ2_S>(w, xq, K);
        case GGML_TYPE_ZNQ2_SM: return mmvq_glu_dot<GGML_TYPE_ZNQ2_SM>(w, xq, K);
        case GGML_TYPE_ZNQ3_SM: return mmvq_glu_dot<GGML_TYPE_ZNQ3_SM>(w, xq, K);
        case GGML_TYPE_ZNQ4_SM: return mmvq_glu_dot<GGML_TYPE_ZNQ4_SM>(w, xq, K);
        case GGML_TYPE_ZNQ5_SM: return mmvq_glu_dot<GGML_TYPE_ZNQ5_SM>(w, xq, K);
        case GGML_TYPE_ZNQ6_SM: return mmvq_glu_dot<GGML_TYPE_ZNQ6_SM>(w, xq, K);
        case GGML_TYPE_ZNQ7_SM: return mmvq_glu_dot<GGML_TYPE_ZNQ7_SM>(w, xq, K);
        case GGML_TYPE_IQ4_NL: return mmvq_glu_dot<GGML_TYPE_IQ4_NL>(w, xq, K);
        case GGML_TYPE_IQ4_XS: return mmvq_glu_dot<GGML_TYPE_IQ4_XS>(w, xq, K);
        case GGML_TYPE_IQ3_S: return mmvq_glu_dot<GGML_TYPE_IQ3_S>(w, xq, K);
        default: NO_DEVICE_CODE; return 0.0f;
    }
}

bool ggml_cuda_mmvq_supported_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_ZNQ2_M:
        case GGML_TYPE_ZNQ2_L:
        case GGML_TYPE_ZNQ3_S:
        case GGML_TYPE_ZNQ3_M:
        case GGML_TYPE_ZNQ3_L:
        case GGML_TYPE_ZNQ4_S:
        case GGML_TYPE_ZNQ4_M:
        case GGML_TYPE_ZNQ4_L:
        case GGML_TYPE_ZNQ5_S:
        case GGML_TYPE_ZNQ5_M:
        case GGML_TYPE_ZNQ5_L:
        case GGML_TYPE_ZNQ6_S:
        case GGML_TYPE_ZNQ6_M:
        case GGML_TYPE_ZNQ6_L:
        case GGML_TYPE_ZNQ7_S:
        case GGML_TYPE_ZNQ7_M:
        case GGML_TYPE_ZNQ7_L:
        case GGML_TYPE_ZNQ2_S:
        case GGML_TYPE_ZNQ2_SM:
        case GGML_TYPE_ZNQ3_SM:
        case GGML_TYPE_ZNQ4_SM:
        case GGML_TYPE_ZNQ5_SM:
        case GGML_TYPE_ZNQ6_SM:
        case GGML_TYPE_ZNQ7_SM:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

struct mmvq_glu_weights {
    const char * data;
    ggml_type type;
    size_t stride_row;
    size_t stride_expert;
    const float * bias;
    size_t stride_bias;
    const float * scale;
};

template <bool quantize>
static __global__ void mul_mat_vec_glu(
        const mmvq_glu_weights gate, const mmvq_glu_weights up,
        const float * x, const block_q8_1 * xq, const int32_t * ids,
        void * dst, const int K, const int rows, const int routes_per_token, const int channels_x,
        const size_t stride_x, const size_t stride_token_x, const size_t stride_xq, const size_t stride_token_xq,
        const size_t stride_ids, const ggml_glu_op glu_op, const float glu_limit) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps = 8;
    constexpr int rows_per_block = quantize ? QK8_1 : nwarps/2;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int route = blockIdx.y;
    const int token = route / routes_per_token;
    const int slot = route % routes_per_token;
    const int expert = ids ? ids[token*stride_ids + slot] : 0;
    const int channel = slot % channels_x;
    const int row_base = blockIdx.x*rows_per_block;
    if (expert < 0) {
        if constexpr (quantize) {
            if (warp == 0 && lane < QK8_1) {
                block_q8_1 & out = ((block_q8_1 *) dst)[int64_t(route)*(rows/QK8_1) + blockIdx.x];
                out.qs[lane] = 0;
                if (lane == 0) {
                    out.ds = make_half2(0.0f, 0.0f);
                }
            }
        } else if (warp == 0) {
            for (int r = lane; r < rows_per_block; r += warp_size) {
                if (row_base + r < rows) {
                    ((float *) dst)[int64_t(route)*rows + row_base + r] = 0.0f;
                }
            }
        }
        return;
    }
    const mmvq_glu_weights w = (warp & 1) ? up : gate;
    const float * xr = x ? x + token*stride_token_x + channel*stride_x : nullptr;
    const block_q8_1 * xqr = xq ? xq + token*stride_token_xq + channel*stride_xq : nullptr;

    __shared__ float projections[2][rows_per_block];
    __shared__ float values[rows_per_block];

    for (int r = warp/2; r < rows_per_block; r += nwarps/2) {
        const int row = row_base + r;
        float sum = 0.0f;
        if (row < rows) {
            const void * wr = w.data + expert*w.stride_expert + row*w.stride_row;
            sum = mmvq_glu_dot(w.type, wr, xr, xqr, K);
        }
        sum = warp_reduce_sum<warp_size>(sum);
        if (lane == 0) {
            if (w.scale) {
                sum *= w.scale[expert];
            }
            if (w.bias && row < rows) {
                sum += w.bias[expert*w.stride_bias + row];
            }
            projections[warp & 1][r] = sum;
        }
    }
    __syncthreads();

    if (warp == 0) {
        for (int r = lane; r < rows_per_block; r += warp_size) {
            const float g = projections[0][r];
            const float u = projections[1][r];
            float result;
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:       result = ggml_cuda_op_silu_single(g)*u;                 break;
                case GGML_GLU_OP_GEGLU:        result = ggml_cuda_op_gelu_single(g)*u;                 break;
                case GGML_GLU_OP_SWIGLU_OAI:   result = ggml_cuda_op_swiglu_oai_single(g, u);           break;
                case GGML_GLU_OP_SWIGLU_CLAMP: result = ggml_cuda_op_swiglu_clamp_single(g, u, glu_limit); break;
                default: NO_DEVICE_CODE; result = 0.0f;
            }
            if constexpr (quantize) {
                values[r] = result;
            } else if (row_base + r < rows) {
                ((float *) dst)[int64_t(route)*rows + row_base + r] = result;
            }
        }
    }

    if constexpr (quantize) {
        __syncthreads();
        if (warp == 0 && lane < QK8_1) {
            const float value = values[lane];
            const float amax = warp_reduce_max<QK8_1>(fabsf(value));
            const float sum = warp_reduce_sum<QK8_1>(value);
            const float d = amax / 127.0f;
            block_q8_1 & out = ((block_q8_1 *) dst)[int64_t(route)*(rows/QK8_1) + blockIdx.x];
            out.qs[lane] = amax == 0.0f ? 0 : roundf(value / d);
            if (lane == 0) {
                out.ds = make_half2(d, sum);
            }
        }
    }
}

bool ggml_cuda_mul_mat_vec_glu(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * x, const ggml_tensor * ids,
        ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host & fusion) {
    const auto supported = [](ggml_type type) {
        return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || ggml_cuda_mmvq_supported_type(type);
    };
    if (!supported(gate->type) || !supported(up->type) || !ggml_are_same_shape(gate, up) ||
            gate->nb[0] != ggml_type_size(gate->type) || up->nb[0] != ggml_type_size(up->type) ||
            gate->ne[3] != 1 || x->ne[3] != 1 || dst->ne[3] != 1 ||
            x->ne[0] != up->ne[0] || (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_Q8_1) ||
            !ggml_is_contiguous_1(x) || !ggml_is_contiguous(dst) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_Q8_1)) {
        return false;
    }

    const bool quantize = dst->type == GGML_TYPE_Q8_1;
    if (quantize && (ggml_cuda_info().devices[ctx.device].warp_size != QK8_1 || dst->ne[0] % QK8_1 != 0)) {
        return false;
    }
    if (fusion.glu_op != GGML_GLU_OP_SWIGLU && fusion.glu_op != GGML_GLU_OP_GEGLU &&
            fusion.glu_op != GGML_GLU_OP_SWIGLU_OAI && fusion.glu_op != GGML_GLU_OP_SWIGLU_CLAMP) {
        return false;
    }

    const int64_t tokens = ids ? x->ne[2] : x->ne[1];
    const int64_t routes = ids ? ids->ne[0] : 1;
    if (tokens > MMVQ_MAX_BATCH_SIZE || dst->ne[0] != up->ne[1] ||
            (ids && (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[1] != tokens ||
                ids->ne[2] != 1 || ids->ne[3] != 1 || (x->ne[1] != 1 && x->ne[1] != routes) ||
                dst->ne[1] != routes || dst->ne[2] != tokens)) ||
            (!ids && (up->ne[2] != 1 || x->ne[2] != 1 || dst->ne[1] != tokens || dst->ne[2] != 1))) {
        return false;
    }

    const auto valid_bias = [ids, up](const ggml_tensor * bias) {
        return bias == nullptr || (bias->type == GGML_TYPE_F32 && ggml_is_contiguous_1(bias) &&
            bias->ne[0] == up->ne[1] && bias->ne[1] == (ids ? up->ne[2] : 1) && bias->ne[2] == 1 && bias->ne[3] == 1);
    };
    const auto valid_scale = [ids, up](const ggml_tensor * scale) {
        return scale == nullptr || (scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
            ggml_nelements(scale) == (ids ? up->ne[2] : 1));
    };
    if (!valid_bias(fusion.gate_bias) || !valid_bias(fusion.x_bias) ||
            !valid_scale(fusion.gate_scale) || !valid_scale(fusion.x_scale)) {
        return false;
    }

    const bool needs_q8 = ggml_is_quantized(gate->type) || ggml_is_quantized(up->type);
    if ((needs_q8 || x->type == GGML_TYPE_Q8_1) && x->ne[0] % QK8_1 != 0) {
        return false;
    }
    ggml_cuda_pool_alloc<char> quantized_x(ctx.pool());
    const block_q8_1 * xq = nullptr;
    size_t stride_xq = 0, stride_token_xq = 0;
    const float * xf = x->type == GGML_TYPE_F32 ? (const float *) x->data : nullptr;
    if (x->type == GGML_TYPE_Q8_1) {
        xq = (const block_q8_1 *) x->data;
        stride_xq = x->nb[1]/sizeof(block_q8_1);
        stride_token_xq = x->nb[2]/sizeof(block_q8_1);
    } else if (needs_q8) {
        const int64_t padded = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING);
        quantized_x.alloc(x->ne[1]*x->ne[2]*padded/QK8_1*sizeof(block_q8_1));
        quantize_row_q8_1_cuda(xf, x->type, quantized_x.get(), x->ne[0],
            x->nb[1]/sizeof(float), x->nb[2]/sizeof(float), x->nb[3]/sizeof(float),
            padded, x->ne[1], x->ne[2], 1, ctx.stream());
        xq = (const block_q8_1 *) quantized_x.get();
        stride_xq = padded/QK8_1;
        stride_token_xq = x->ne[1]*stride_xq;
    }

    const auto weights = [](const ggml_tensor * w, const ggml_tensor * bias, const ggml_tensor * scale) {
        return mmvq_glu_weights{ (const char *) w->data, w->type, w->nb[1], w->nb[2],
            bias ? (const float *) bias->data : nullptr, bias ? bias->nb[1]/sizeof(float) : 0,
            scale ? (const float *) scale->data : nullptr };
    };
    const int rows_per_block = quantize ? QK8_1 : 4;
    const dim3 blocks((dst->ne[0] + rows_per_block - 1)/rows_per_block, routes*tokens, 1);
    const dim3 threads(ggml_cuda_info().devices[ctx.device].warp_size, 8, 1);
    const ggml_cuda_kernel_launch_params params(blocks, threads, 0, ctx.stream());
    const size_t stride_x = x->type == GGML_TYPE_F32 ? x->nb[1]/sizeof(float) : 0;
    const size_t stride_token_x = x->type == GGML_TYPE_F32 ? x->nb[2]/sizeof(float) : 0;
    if (!ids) {
        stride_token_xq = stride_xq;
    }
    const auto kernel = quantize ? mul_mat_vec_glu<true> : mul_mat_vec_glu<false>;
    ggml_cuda_kernel_launch(kernel, params,
        weights(gate, fusion.gate_bias, fusion.gate_scale), weights(up, fusion.x_bias, fusion.x_scale),
        xf, xq, ids ? (const int32_t *) ids->data : nullptr, dst->data,
        (int) x->ne[0], (int) dst->ne[0], (int) routes, ids ? (int) x->ne[1] : 1,
        stride_x, ids ? stride_token_x : stride_x, stride_xq, stride_token_xq,
        ids ? ids->nb[1]/sizeof(int32_t) : size_t(0), fusion.glu_op, fusion.glu_limit);
    CUDA_CHECK(cudaGetLastError());
    return true;
}


bool ggml_cuda_mul_mat_vec_q_glu_q8_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst_q8, const ggml_glu_op glu_op, const float glu_limit) {
    if (gate == nullptr || up == nullptr || src1 == nullptr || ids == nullptr || dst_q8 == nullptr ||
            gate->type != up->type || src1->type != GGML_TYPE_Q8_1 || ids->type != GGML_TYPE_I32 ||
            dst_q8->type != GGML_TYPE_Q8_1) {
        return false;
    }

    // The Q8_1 quantizer below maps one physical wave to one 32-value block.
    // Other wave sizes keep using the existing two-kernel GLU + quant path.
    if (ggml_cuda_info().devices[ctx.device].warp_size != QK8_1) {
        return false;
    }

    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU &&
            glu_op != GGML_GLU_OP_SWIGLU_OAI && glu_op != GGML_GLU_OP_SWIGLU_CLAMP) {
        return false;
    }

    if (!ggml_are_same_shape(gate, up) || !ggml_are_same_stride(gate, up) ||
            gate->ne[3] != 1 || src1->ne[0] != up->ne[0] ||
            src1->ne[1] != 1 || src1->ne[2] != ids->ne[1] || src1->ne[3] != 1 ||
            ids->ne[2] != 1 || ids->ne[3] != 1 ||
            dst_q8->ne[0] != up->ne[1] || dst_q8->ne[1] != ids->ne[0] ||
            dst_q8->ne[2] != ids->ne[1] || dst_q8->ne[3] != 1 ||
            dst_q8->ne[0] % QK8_1 != 0 || src1->ne[0] % QK8_1 != 0 ||
            up->nb[0] != ggml_type_size(up->type) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }

    switch (up->type) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q1_0>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q2_0>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q4_0>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q4_1>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q5_0>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q5_1>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q8_0>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_MXFP4>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_NVFP4>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q2_K>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q3_K>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q4_K>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q5_K>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_Q6_K>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_IQ2_XXS>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_IQ2_XS>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_IQ2_S>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_IQ3_XXS>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_IQ1_S>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_IQ1_M>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ2_M:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ2_M>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ2_L:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ2_L>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ3_S:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ3_S>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ3_M:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ3_M>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ3_L:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ3_L>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ4_S:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ4_S>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ4_M:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ4_M>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ4_L:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ4_L>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ5_S:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ5_S>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ5_M:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ5_M>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ5_L:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ5_L>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ6_S:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ6_S>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ6_M:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ6_M>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ6_L:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ6_L>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ7_S:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ7_S>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ7_M:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ7_M>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ7_L:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ7_L>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ2_S:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ2_S>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ2_SM:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ2_SM>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ3_SM:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ3_SM>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ4_SM:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ4_SM>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ5_SM:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ5_SM>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ6_SM:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ6_SM>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_ZNQ7_SM:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_ZNQ7_SM>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_IQ4_NL>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_IQ4_XS>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_glu_q8_1_launch<GGML_TYPE_IQ3_S>(ctx, gate, up, src1, ids, dst_q8, glu_op, glu_limit);
            return true;
        default:
            return false;
    }
}

#if defined(GGML_USE_HIP)
thread_local const uint4 * g_mmvq_moe_groups = nullptr;

static __global__ void mmvq_moe_build_groups(
        const int32_t * __restrict__ ids,
        uint4 * __restrict__ groups,
        const int nchannels_dst,
        const int ncols_dst,
        const int ids_stride) {
    constexpr int MAX_R = 256;
    __shared__ int32_t s_ids[MAX_R];
    __shared__ uint16_t s_route[MAX_R];
    __shared__ uint32_t s_group_count;

    const int tid = threadIdx.x;
    const int total_r = nchannels_dst * ncols_dst;
    if (tid == 0) {
        s_group_count = 0;
    }
    if (tid < total_r) {
        const int tok = tid / nchannels_dst;
        const int ch = tid - tok * nchannels_dst;
        s_ids[tid] = ids[ch + tok * ids_stride];
        s_route[tid] = uint16_t(ch | (tok << 8));
    }
    __syncthreads();

    if (tid < total_r) {
        const int32_t id = s_ids[tid];
        if (id < 0) {
            const uint32_t slot = atomicAdd(&s_group_count, 1u);
            groups[slot] = make_uint4(uint32_t(-1), 1u, uint32_t(s_route[tid]), 0u);
        } else {
            int rank = 0;
            for (int j = 0; j < tid; ++j) {
                rank += (s_ids[j] == id);
            }
            if ((rank & 3) == 0) {
                uint16_t r[4] = { s_route[tid], 0, 0, 0 };
                int cnt = 1;
                for (int j = tid + 1; j < total_r && cnt < 4; ++j) {
                    if (s_ids[j] == id) {
                        r[cnt++] = s_route[j];
                    }
                }
                const uint32_t slot = atomicAdd(&s_group_count, 1u);
                groups[slot] = make_uint4(
                    uint32_t(id),
                    uint32_t(cnt),
                    uint32_t(r[0]) | (uint32_t(r[1]) << 16),
                    uint32_t(r[2]) | (uint32_t(r[3]) << 16));
            }
        }
    }
    __syncthreads();

    const int ng = int(s_group_count);
    for (int i = ng + tid; i < total_r; i += blockDim.x) {
        groups[i] = make_uint4(0u, 0u, 0u, 0u);
    }
}
#endif

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 || src1->type == GGML_TYPE_Q8_1);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    void          *  dst_d =                           dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1 || fusion->gate == nullptr);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == dst->type && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            // F32, or BF16 for a BF16 result without ids and gate (e.g. the residual of MUL_MAT + ADD)
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32 ||
                (fusion->x_bias->type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_BF16 && !ids && !fusion->gate));
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias      = fusion->x_bias->data;
            fusion_local.x_bias_type = fusion->x_bias->type;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const void * src1_q8_1_d = nullptr;
    int64_t s11;
    int64_t s12;
    int64_t s13;

    if (src1->type == GGML_TYPE_Q8_1) {
        GGML_ASSERT(ne10 % QK8_1 == 0);
        src1_q8_1_d = src1->data;
        s11 = src1->nb[1] / sizeof(block_q8_1);
        s12 = src1->nb[2] / sizeof(block_q8_1);
        s13 = src1->nb[3] / sizeof(block_q8_1);
    } else {
        const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        // [TAG_CONVERT_SCRATCH] the producer of src1 may have written the q8_1 rows already
        src1_q8_1_d = ggml_cuda_convert_lookup(ctx, src1, GGML_TYPE_Q8_1);
        if (src1_q8_1_d == nullptr) {
            src1_q8_1.alloc(ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
            const int64_t src_s11 = src1->nb[1] / ts_src1;
            const int64_t src_s12 = src1->nb[2] / ts_src1;
            const int64_t src_s13 = src1->nb[3] / ts_src1;
            quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, src_s11, src_s12, src_s13,
                                   ne10_padded, ne11, ne12, ne13, stream);
            src1_q8_1_d = src1_q8_1.get();
        }
        s11 = ne10_padded / QK8_1;
        s12 = ne11*s11;
        s13 = ne12*s12;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    if (!ids && dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) == GGML_HINT_EXACT_BATCH && ncols_dst > 1) {
        // Keep the single-column reduction order and quantize the input only once.
        for (int64_t col = 0; col < ncols_dst; ++col) {
            mul_mat_vec_q_switch_type(
                src0->data, src0->type, (const block_q8_1 *) src1_q8_1_d + col*stride_col_y, nullptr,
                fusion_local, (char *) dst_d + col*stride_col_dst*ts_dst, dst->type, ne00,
                ne01,              1,             ne0, s01, stride_col_y,     stride_col_dst,
                ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
                ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
        }
        return;
    }

#if defined(GGML_USE_HIP)
    ggml_cuda_pool_alloc<uint4> moe_groups_buf(ctx.pool());
    const uint4 * prev_moe_groups = g_mmvq_moe_groups;
    const int cc_cur = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int min_cols_group = (src0->type == GGML_TYPE_MXFP4) ? 2 : 5;
    if (GGML_CUDA_CC_IS_RDNA2(cc_cur) && ids && ncols_dst >= min_cols_group &&
            nchannels_dst > 0 && nchannels_dst <= 256 && ncols_dst <= 256 &&
            nchannels_dst * ncols_dst <= 256 &&
            fusion_local.shared_up == nullptr &&
            fusion_local.x_scale == nullptr &&
            fusion_local.gate_scale == nullptr &&
            (src0->type == GGML_TYPE_MXFP4 || znq_bits_cuda(src0->type) != 0)) {
        const int total_r = int(nchannels_dst * ncols_dst);
        moe_groups_buf.alloc(total_r);
        mmvq_moe_build_groups<<<1, 256, 0, stream>>>(
            ids_d, moe_groups_buf.get(), int(nchannels_dst), int(ncols_dst), int(ids_stride));
        g_mmvq_moe_groups = moe_groups_buf.get();
    } else {
        g_mmvq_moe_groups = nullptr;
    }
#endif

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, dst->type, ne00,
        ne01,              ncols_dst,     ne0, s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);

#if defined(GGML_USE_HIP)
    g_mmvq_moe_groups = prev_moe_groups;
#endif
}

void ggml_cuda_mul_mat_vec_q_pair(ggml_backend_cuda_context & ctx, ggml_tensor * dst0, ggml_tensor * dst1) {
    const ggml_tensor * src1 = dst0->src[1];
    GGML_ASSERT(src1 == dst1->src[1] && dst0->src[2] == dst1->src[2]);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float));
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    const size_t nbytes = src1->ne[3]*src1->ne[2]*src1->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    ggml_cuda_pool_alloc<char> quantized(ctx.pool(), nbytes);
    quantize_row_q8_1_cuda(src1->data, src1->type, quantized.get(),
        src1->ne[0], src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float), src1->nb[3]/sizeof(float),
        ne10_padded, src1->ne[1], src1->ne[2], src1->ne[3], ctx.stream());

    ggml_tensor q8 = *src1;
    q8.type = GGML_TYPE_Q8_1;
    q8.data = quantized.get();
    q8.nb[0] = sizeof(block_q8_1);
    q8.nb[1] = ne10_padded/QK8_1 * sizeof(block_q8_1);
    q8.nb[2] = src1->ne[1]*q8.nb[1];
    q8.nb[3] = src1->ne[2]*q8.nb[2];
    q8.buffer = nullptr;
    q8.view_src = nullptr;
    q8.view_offs = 0;
    ggml_cuda_mul_mat_vec_q(ctx, dst0->src[0], &q8, dst0->src[2], dst0);
    ggml_cuda_mul_mat_vec_q(ctx, dst1->src[0], &q8, dst1->src[2], dst1);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, GGML_TYPE_F32, ne00, row_diff, src1_ncols, row_diff, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
