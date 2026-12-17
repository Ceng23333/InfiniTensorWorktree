#include <cstdint>
namespace infini { namespace rt { namespace runtime {
int GetDevice(int* device);
int SetDevice(int device);
} } }
extern "C" int infinirtGetDevice(int* device) {
    return infini::rt::runtime::GetDevice(device);
}
extern "C" int infinirtSetDevice(int device) {
    return infini::rt::runtime::SetDevice(device);
}
