#include <stdint.h>
#include <math.h>
/* Farthest point sampling, same arithmetic as the numpy loop in pretrain.PretrainSet:
   dist = min(dist, sum((xyz - xyz[far])**2)) in float32; far = first argmax. */
void fps(const float *xyz, int64_t n, int64_t g, int64_t start, int64_t *centers, float *dist) {
    for (int64_t i = 0; i < n; i++) dist[i] = INFINITY;
    int64_t far = start;
    for (int64_t k = 0; k < g; k++) {
        centers[k] = far;
        float cx = xyz[3*far], cy = xyz[3*far+1], cz = xyz[3*far+2];
        float best = -1.f; int64_t arg = 0;
        for (int64_t i = 0; i < n; i++) {
            float dx = xyz[3*i] - cx, dy = xyz[3*i+1] - cy, dz = xyz[3*i+2] - cz;
            float d = dx*dx + dy*dy + dz*dz;
            if (d < dist[i]) dist[i] = d;
            if (dist[i] > best) { best = dist[i]; arg = i; }
        }
        far = arg;
    }
}
