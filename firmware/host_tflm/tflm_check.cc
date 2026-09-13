// tflm_check <model.tflite> <arena_bytes> [input.i8 output.f32]
//   Loads the model with the firmware's op resolver, allocates it, prints the arena bytes used,
//   and (optionally) runs one raw int8 input file, writing every float output concatenated.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

static std::vector<uint8_t> read_file(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t)n);
    if (fread(buf.data(), 1, (size_t)n, f) != (size_t)n) { fprintf(stderr, "short read %s\n", path); exit(2); }
    fclose(f);
    return buf;
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: %s model.tflite arena_bytes [input.i8 output.f32]\n", argv[0]); return 2; }
    std::vector<uint8_t> model_buf = read_file(argv[1]);
    size_t arena_bytes = (size_t)atol(argv[2]);
    const tflite::Model *model = tflite::GetModel(model_buf.data());
    if (model->version() != TFLITE_SCHEMA_VERSION) { fprintf(stderr, "schema version mismatch\n"); return 3; }
    tflite::MicroMutableOpResolver<10> resolver;   // identical to main/tflm_models.cc
    resolver.AddConv2D(); resolver.AddDepthwiseConv2D(); resolver.AddAdd(); resolver.AddPad(); resolver.AddMaxPool2D();
    resolver.AddPrelu(); resolver.AddDequantize(); resolver.AddLogistic(); resolver.AddReshape(); resolver.AddConcatenation();
    std::vector<uint8_t> arena(arena_bytes + 64);
    uint8_t *arena_ptr = (uint8_t *)(((uintptr_t)arena.data() + 15) & ~(uintptr_t)15);
    tflite::MicroInterpreter interp(model, resolver, arena_ptr, arena_bytes);
    if (interp.AllocateTensors() != kTfLiteOk) { printf("{\"ok\":0,\"error\":\"AllocateTensors failed\"}\n"); return 4; }
    TfLiteTensor *in = interp.input(0);
    printf("{\"ok\":1,\"arena_used\":%zu,\"input_bytes\":%zu,\"input_type\":%d,\"outputs\":%zu", interp.arena_used_bytes(), in->bytes, (int)in->type, interp.outputs_size());
    if (argc >= 5) {
        std::vector<uint8_t> input = read_file(argv[3]);
        if (input.size() != in->bytes) { printf(",\"error\":\"input size %zu != %zu\"}\n", input.size(), in->bytes); return 5; }
        memcpy(in->data.raw, input.data(), in->bytes);
        if (interp.Invoke() != kTfLiteOk) { printf(",\"error\":\"Invoke failed\"}\n"); return 6; }
        FILE *f = fopen(argv[4], "wb");
        printf(",\"output_sizes\":[");
        for (size_t i = 0; i < interp.outputs_size(); i++) {
            TfLiteTensor *o = interp.output(i);
            size_t count = o->bytes / sizeof(float);
            printf("%s%zu", i ? "," : "", count);
            if (o->type != kTfLiteFloat32) { printf("],\"error\":\"output %zu not float\"}\n", i); return 7; }
            fwrite(o->data.f, sizeof(float), count, f);
        }
        printf("]");
        fclose(f);
    }
    printf("}\n");
    return 0;
}
