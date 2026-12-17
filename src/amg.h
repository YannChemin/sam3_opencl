/* SPDX-License-Identifier: Unlicense */

#ifndef SAM3CL_AMG_H
#define SAM3CL_AMG_H

#include "sam3_model.h"
#include "sam3_text.h"

/* The image being segmented: tightly packed 8-bit RGB, and a validity
 * byte per pixel (0 = no data). */
struct sam_image {
    int rows, cols;
    const unsigned char *rgb;
    const unsigned char *valid;
};

/* Build the SAM 3 encoder input for the crop (x0, y0, w, h) of img:
 * resize the 8-bit pixels to 1008 x 1008 regardless of the aspect ratio
 * (antialiased bilinear, as Sam3Processor does) and map them to [-1, 1],
 * giving 3 x 1008 x 1008 CHW. */
void image_encoder_input(const struct sam_image *img, int x0, int y0, int w,
                         int h, float *out);

/* One accepted mask, stored as a byte map over its bounding box in
 * region cell coordinates (inclusive box). */
struct sam_mask {
    int x0, y0, x1, y1; /* Image pixels, inclusive. */
    unsigned char *m;
    float iou, stability; /* Text detection: score, stability. */
    double crop_score;    /* 1 / crop area, for cross-crop NMS. */
    int label;            /* Text prompt index, -1 for point prompts. */
    long area;
};

struct mask_list {
    int n, cap;
    struct sam_mask *v;
};

/* SAM2AutomaticMaskGenerator parameters (same names and defaults as the
 * Python class), plus the tiling of regions larger than one crop. */
struct amg_params {
    int points_per_side;
    double pred_iou_thresh;
    double stability_thresh;
    double stability_offset;
    double box_nms_thresh;
    int crop_layers;
    double crop_nms_thresh;
    double crop_overlap_ratio;
    int crop_points_downscale;
    int min_region_area;
    int tile_size;
    int tile_overlap;
    const char *dump_dir; /* Debug dumps of encoder input/embedding. */
    /* Text prompts: with nprompts > 0, each crop is searched for the
     * concepts instead of being prompted with a point grid. */
    struct sam3_text *text;
    int nprompts;
    double text_thresh;
};

/* Add the encoder, decoder or text detector work and the cleaning of a
 * W x H image to the run's progress plan, for decoder batches of batch
 * point prompts. */
void amg_plan(int W, int H, const struct amg_params *p, int batch);

/* Number of crops of a W x H image, and its tiles along x and y. */
int amg_crops(int W, int H, const struct amg_params *p, int *nx, int *ny);

void amg_generate(struct sam_model *m, const struct sam_image *img,
                  const struct amg_params *p, struct mask_list *out);

void mask_list_free(struct mask_list *l);

#endif /* SAM3CL_AMG_H */
