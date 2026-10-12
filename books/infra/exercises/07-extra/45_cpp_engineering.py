"""实际C++17编译/静态与动态链接，RAII/virtual/const/template检查。

新目录保留源码与中间产物；生成CMake示例但本次走显式编译链路，不执行清理。
"""
import ctypes
from pathlib import Path
import subprocess
import uuid


HEADER=r'''#pragma once
#include <cstddef>
#include <memory>
extern "C" double dot(const double* a, const double* b, std::size_t n);
inline int destroyed = 0;
struct Operation {
    virtual ~Operation() = default;
    virtual int apply(int x) const = 0;
};
struct Affine final : Operation {
    ~Affine() override { ++destroyed; }
    int apply(int x) const override { return 2*x+1; }
};
inline std::unique_ptr<Operation> make_operation() { return std::make_unique<Affine>(); }
template<std::size_t N> constexpr std::size_t triangular() { return N*(N+1)/2; }
'''
LIBRARY=r'''#include "ops.hpp"
extern "C" double dot(const double* a, const double* b, std::size_t n) {
    double result=0;
    for (std::size_t i=0; i<n; ++i) result += a[i]*b[i];
    return result;
}
'''
MAIN=r'''#include "ops.hpp"
#include <cassert>
#include <iostream>
#include <type_traits>
#include <vector>
int main() {
    double value=1, other=9;
    const double* read_only=&value;
    double* const fixed=&value;
    *fixed=2; assert(*read_only==2);
    read_only=&other; assert(*read_only==9);
    static_assert(std::is_same_v<decltype(read_only), const double*>);
    static_assert(std::is_same_v<decltype(fixed), double* const>);
    static_assert(triangular<4>()==10);
    int result=0;
    { auto operation=make_operation(); result=operation->apply(3); }
    assert(result==7 && destroyed==1);
    std::vector<double> a{1,2,3}, b{4,5,6};
    const auto d=dot(a.data(),b.data(),a.size()); assert(d==32);
    std::cout << "dot=" << d << " virtual=" << result << " destroyed=" << destroyed
              << " constexpr=" << triangular<4>() << " const_checks=passed\n";
}
'''
CMAKE=r'''cmake_minimum_required(VERSION 3.16)
project(infra_cpp_demo LANGUAGES CXX)
add_library(ops_static STATIC ops.cpp)
add_library(ops_shared SHARED ops.cpp)
target_compile_features(ops_static PUBLIC cxx_std_17)
target_compile_features(ops_shared PUBLIC cxx_std_17)
add_executable(demo_static main.cpp)
add_executable(demo_shared main.cpp)
target_link_libraries(demo_static PRIVATE ops_static)
target_link_libraries(demo_shared PRIVATE ops_shared)
'''


def main():
    directory=Path('.exercise-artifacts')/'45-cpp'/uuid.uuid4().hex
    directory.mkdir(parents=True,exist_ok=False)
    for name,source in [('ops.hpp',HEADER),('ops.cpp',LIBRARY),('main.cpp',MAIN),('CMakeLists.txt',CMAKE)]:
        (directory/name).write_text(source,encoding='utf-8')
    def command(arguments):
        return subprocess.run(arguments,cwd=directory,capture_output=True,text=True,check=True).stdout
    print(command(['g++','--version']).splitlines()[0])
    common=['g++','-std=c++17','-O2','-Wall','-Wextra','-Werror','-fPIC','-save-temps=obj']
    command(common+['-c','ops.cpp','-o','ops.o'])
    command(common+['-c','main.cpp','-o','main.o'])
    command(['ar','rcs','libops.a','ops.o'])
    command(['g++','-save-temps=obj','-shared','ops.o','-o','libops.so'])
    command(['g++','-save-temps=obj','main.o','libops.a','-o','demo_static'])
    command(['g++','-save-temps=obj','main.o','-L.','-lops','-Wl,-rpath,$ORIGIN','-o','demo_shared'])
    static=command(['./demo_static']).strip(); shared=command(['./demo_shared']).strip()
    assert static==shared
    print(f'static-linked: {static}'); print(f'shared-linked: {shared}')
    library=ctypes.CDLL(str(directory/'libops.so'))
    library.dot.argtypes=[ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double),ctypes.c_size_t]
    library.dot.restype=ctypes.c_double
    a=(ctypes.c_double*3)(1,2,3); b=(ctypes.c_double*3)(4,5,6)
    assert library.dot(a,b,3)==32
    print('C ABI ctypes call: dot=32')
    failures={
        'write through pointer-to-const':'int main(){int x=1; const int* p=&x; *p=2;}',
        'rebind const pointer':'int main(){int x=1,y=2; int* const p=&x; p=&y;}',
        'wrong override signature':'struct B{virtual int f(int)=0;}; struct D:B{int f(double) override{return 0;}};',
    }
    for name,source in failures.items():
        result=subprocess.run(['g++','-std=c++17','-x','c++','-fsyntax-only','-'],input=source,
                              capture_output=True,text=True,cwd=directory)
        assert result.returncode!=0
        print(f'compiler rejected: {name}')
    print('CMakeLists.txt generated for equivalent targets; CMake configure/build not executed')
    print('CPU编译与链接功能实验，无虚函数/模板性能排名。产物保留在 .exercise-artifacts/45-cpp/ 新子目录。')


if __name__=='__main__': main()
