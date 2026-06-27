/*
 * rul_inference.cpp — TFLite Micro inference stub for C-MAPSS RUL on an MCU.
 *
 * TARGET: STM32 (Cortex-M4/M7) or ESP32. Runs the INT8 model produced by
 *         edge_export.py (cnn_model.c) entirely on-device, no network.
 *
 * This is a TEACHING STUB. It compiles against TensorFlow Lite for
 * Microcontrollers (TFLM) + CMSIS-NN. It shows the five things every TFLM
 * program must do; wire your real sensor read into `fill_input_window()`.
 *
 * THE BIG MENTAL SHIFT FROM PYTORCH:
 *   - No dynamic graphs, no malloc at inference time. You hand TFLM ONE fixed
 *     block of RAM (the "tensor arena") and it lives inside that forever.
 *   - Everything is INT8. Inputs must be quantized (real -> int8) before the
 *     model, and outputs dequantized (int8 -> real) after.
 *   - If the arena is too small, the interpreter fails at AllocateTensors().
 *     Sizing the arena is the #1 embedded gotcha — see kTensorArenaSize below.
 *
 * BUILD: include this in an STM32CubeIDE / ESP-IDF / PlatformIO project that
 * has the tflite-micro library and CMSIS-NN added. See firmware/README.md.
 */

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

// The model, emitted by edge_export.py as a C byte array (xxd-style).
//   python edge_export.py --model cnn   ->   export/cnn_model.c
extern const unsigned char g_model[];
extern const unsigned int  g_model_len;

// ---- Problem dimensions (must match data_prep.py) ----
constexpr int kSeqLen   = 30;   // 30 cycles per window
constexpr int kFeatures = 16;   // features kept after dropping dead sensors
constexpr int kInputSize = kSeqLen * kFeatures;

// ---- Tensor arena: the ONE fixed RAM block TFLM works inside ----
// Sizing rule of thumb: start generous, then shrink. A small 1D-CNN like ours
// typically needs only a few KB to low tens of KB. MEASURE the true requirement
// on-device: call interpreter.arena_used_bytes() after AllocateTensors() and
// trim to that value + a small margin. This number is NOT known until you run.
constexpr int kTensorArenaSize = 16 * 1024;   // 16 KB — adjust after measuring
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

// TFLM globals (static — no heap).
namespace {
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
}  // namespace

// Pull in only the ops our model actually uses. Keeping this list minimal is
// how you keep flash small — do NOT use AllOpsResolver in production.
// A 1D-CNN here uses: Conv2D (TFLite maps Conv1d->Conv2d), Relu, Mean (pool),
// FullyConnected (the head), plus Quantize/Dequantize at the edges.
using RulOpResolver = tflite::MicroMutableOpResolver<6>;
static TfLiteStatus register_ops(RulOpResolver& r) {
  if (r.AddConv2D()         != kTfLiteOk) return kTfLiteError;
  if (r.AddRelu()           != kTfLiteOk) return kTfLiteError;
  if (r.AddMean()           != kTfLiteOk) return kTfLiteError;  // global avg pool
  if (r.AddFullyConnected() != kTfLiteOk) return kTfLiteError;
  if (r.AddQuantize()       != kTfLiteOk) return kTfLiteError;
  if (r.AddDequantize()     != kTfLiteOk) return kTfLiteError;
  return kTfLiteOk;
}

// ---- 1. Setup: call once at boot ----
bool rul_setup() {
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) return false;

  static RulOpResolver resolver;
  if (register_ops(resolver) != kTfLiteOk) return false;

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  // Allocates every tensor inside the arena. Fails if the arena is too small.
  if (interpreter->AllocateTensors() != kTfLiteOk) return false;

  input  = interpreter->input(0);
  output = interpreter->output(0);

  // Sanity: input must be (1, 30, 16) flattened, int8.
  // (Shape order depends on the export; check input->dims in your build.)
  return true;
}

// ---- 2. Get a window of real sensor data ----
// Replace this with your ring-buffer of normalized sensor readings. CRITICAL:
// apply the SAME normalization (mean/std) used in training — export those
// constants from data_prep.py (data['mean'], data['std']) into the firmware.
static void fill_input_window(float window[kSeqLen][kFeatures]) {
  // TODO: copy your latest 30 normalized cycles here.
  for (int t = 0; t < kSeqLen; ++t)
    for (int f = 0; f < kFeatures; ++f)
      window[t][f] = 0.0f;   // placeholder
}

// ---- 3. Quantize float -> int8 using the model's input scale/zero-point ----
static inline int8_t quantize(float x, float scale, int zero_point) {
  int q = (int)(x / scale) + zero_point;
  if (q < -128) q = -128;
  if (q >  127) q =  127;
  return (int8_t)q;
}

// ---- 4. Run one inference, return predicted RUL in cycles ----
float rul_predict() {
  float window[kSeqLen][kFeatures];
  fill_input_window(window);

  const float in_scale = input->params.scale;
  const int   in_zp    = input->params.zero_point;
  int idx = 0;
  for (int t = 0; t < kSeqLen; ++t)
    for (int f = 0; f < kFeatures; ++f)
      input->data.int8[idx++] = quantize(window[t][f], in_scale, in_zp);

  if (interpreter->Invoke() != kTfLiteOk) return -1.0f;

  // 5. Dequantize int8 -> real RUL.
  const float out_scale = output->params.scale;
  const int   out_zp    = output->params.zero_point;
  int8_t raw = output->data.int8[0];
  float rul = (raw - out_zp) * out_scale;
  return rul;   // remember: training clipped RUL at 125 — values saturate there
}

/*
 * MEASURE-ON-DEVICE checklist (do NOT trust laptop projections):
 *   [ ] arena_used_bytes() after AllocateTensors()  -> shrink kTensorArenaSize
 *   [ ] flash used by g_model + tflite-micro lib     -> fits your part?
 *   [ ] inference latency (toggle a GPIO around Invoke(), scope it)
 *   [ ] sustained latency under heat / clock throttling
 *   [ ] accuracy vs the PyTorch model on a few known windows (INT8 drift)
 */
