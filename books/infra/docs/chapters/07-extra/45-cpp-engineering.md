# 第 45 章 C++与工程基础：类型、所有权和构建边界

> 目标：实际编译C++17代码，核对const/virtual/RAII/constexpr，并运行静态/动态链接和C ABI调用。

## 45.1 const修饰哪一层

| 声明 | 指针能重新绑定？ | 能经该指针修改对象？ |
|---|---|---|
| `const T* p` | 能 | 不能 |
| `T* const p` | 不能 | 能，若对象本身可修改 |
| `const T* const p` | 不能 | 不能 |

const访问路径不意味着底层对象永远不可变；非const对象可经其他合法别名修改。[1]
实验通过`T* const`改对象后，`const T*`能读到新值；后者也可改指向另一对象。
另两段代码故意尝试经pointer-to-const写对象、重新绑定const pointer，实际编译器拒绝。
不要用cast掩盖类型约束，更不要修改真正const对象而依赖某台机器“似乎能跑”。

## 45.2 对象所有权与RAII

RAII[^raii] 将资源生命周期绑定到对象：构造获取，析构释放，减少每条退出路径的手工管理。
`std::unique_ptr` 表达独占所有权；裸指针常是访问路径，不能单凭它判断谁负责资源。[3]
指针所指数据有效不意味着异步GPU任务已使用完，GPU资源还要满足stream/事件生命周期。
这与第20–23章的地址、引用和异步依赖是同一类工程问题。

本例factory返回`unique_ptr<Operation>`，离开作用域后派生对象析构计数为1。
vector管理数组存储，传给dot的data指针仅在vector相应存储仍有效时使用。
没有把地址打印当对象有效性的证明，也没有测GPU资源封装。

## 45.3 virtual、override与接口

virtual支持按动态对象类型选择实现；`override` 让编译器核对是否真的覆盖了基类函数。[2]
参数类型、const/ref限定等签名细节可能改变是否覆盖。
实验经基类接口调用派生Affine，`apply(3)=7`；错误参数类型的override被编译器拒绝。
基类采用virtual destructor，确保本例经基类所有权释放派生对象的析构链正确。

不能把虚函数调用统称为固定成本，也不能说编译器永远不能去虚拟化。
接口多态、模板静态选择和运行时数据驱动dispatch适合不同目标，具体成本需观察编译结果与profile。
本章没有虚函数性能比较。

## 45.4 模板与编译期计算

模板按类型/值参数实例化；`constexpr` 函数在满足条件时可用于常量表达式。
实验 `triangular<4>()=10` 并通过static_assert，在编译期检查，不是运行后才assert。
`std::is_same_v` 还在编译期核对两类指针的准确类型。
这是一段最小模板/类型元编程练习，没有覆盖全部SFINAE、concepts或复杂表达式模板。

kernel工程常用模板表达dtype、tile、布局等有限组合，但模板也会增加编译时间、
二进制实例和错误诊断复杂度。编译期确定信息不自动使运行时性能更好。

## 45.5 编译、归档、链接与装载

```mermaid
flowchart LR
    H["头文件 / 源文件"] --> P["预处理"] --> C["编译 / 汇编"] --> O["对象文件.o"]
    O --> A["静态归档.a"] --> LS["链接到程序"]
    O --> D["共享对象.so"] --> LD["程序链接 / 运行时装载"]
```

GCC的`-c`停止在对象文件，链接还需找到符号定义。[4]
声明存在不代表实现已链接；头文件、符号、ABI与运行时搜索路径是不同问题。
静态归档链接所需对象，共享对象参与动态装载；具体格式和命名因平台变化。[4][5]
本章为Linux/GNU工具链，不能把`.a/.so`命名当所有平台要求。

实际编译使用C++17、O2、Wall/Wextra/Werror、PIC，并保留中间文件。
同一dot实现分别组成静态库与共享库，两个程序都得到32。
共享程序使用相对 `$ORIGIN` rpath定位同目录库，不靠写死本机目录。
这个测试没有测装载时间、共享页节省或部署兼容性。

## 45.6 ABI边界与CMake目标

`extern "C"` 用于本例dot导出，Python ctypes按double指针和size_t签名调用，结果同为32。
它不表示任意C++对象、异常、STL容器布局都变成通用跨语言ABI。
真实扩展还需明确ownership、布局、编译器/runtime、异常和设备/stream约定。

CMake描述构建目标及依赖，`add_library(... STATIC/SHARED ...)` 和target link关系组织上述对象。[6]
练习生成两种库、两个可执行目标和C++17 feature的CMakeLists。
本次实际验证使用显式编译/归档/链接命令，**没有执行CMake configure/build**。
生成文件可供读者学习目标关系，但不能称为本机CMake构建已经通过。

工程上优先让include目录、编译特性和link依赖归属正确目标，而不是在项目里堆全局flag。
不同机器和版本应固定可复现工具链，并测试实际装载路径。

## 45.7 模式服务于责任，不服务于类数量

本例Operation/Affine展示Strategy接口，factory负责创建，unique_ptr表达所有权。
这是一个小设计：调用方只需apply，不管理派生对象细节。
生产kernel选择还可能基于shape/dtype/设备能力的registry或静态模板组合。
是否采用Adapter/Factory/Strategy应看变化边界，不能为每个算子机械套一整套类图。

## 45.8 实际结果

g++13.3.0，C++17，CPU：

| 检查 | 结果 |
|---|---|
| 静态/共享程序 | dot32、virtual7、派生析构1、constexpr10 |
| C ABI ctypes | dot32 |
| 经pointer-to-const写对象 | 编译拒绝 |
| 重绑定const pointer | 编译拒绝 |
| 错误override签名 | 编译拒绝 |

每次创建新子目录并保留源码、中间对象与库在`.exercise-artifacts/45-cpp/`，二进制不提交。
这是功能与类型约束检查，无性能、跨平台ABI或真实CUDA扩展结论。

## 45.9 思考题

1. `const T*` 与 `T* const` 限制哪一层，底层对象能否经别名改变？
2. factory返回基类unique_ptr时为什么要考虑析构接口？
3. 编译通过但链接/装载失败分别可能是什么边界问题？

> 📖 **参考答案**：[Q1](../../qa/45-cpp-engineering-qa.md#q1) · [Q2](../../qa/45-cpp-engineering-qa.md#q2) · [Q3](../../qa/45-cpp-engineering-qa.md#q3)

[^raii]: [RAII / ABI](../../glossary.md#raii-abi)。

## 45.10 一手资料

查阅日期：2026-10-12。在线C++工作草案只引用基础规则，本例实际以C++17编译交叉验证。

1. [C++ cv qualifiers](https://eel.is/c++draft/dcl.type.cv)：const访问路径与对象。
2. [C++ virtual functions](https://eel.is/c++draft/class.virtual)：覆盖与动态绑定。
3. [unique_ptr规范](https://eel.is/c++draft/unique.ptr)：所有权和析构。
4. [GCC13.3 Overall Options](https://gcc.gnu.org/onlinedocs/gcc-13.3.0/gcc/Overall-Options.html)：编译阶段与中间产物。
5. [GNU libc Dynamic Linker](https://sourceware.org/glibc/manual/latest/html_node/Dynamic-Linker.html)：动态装载。
6. [CMake3.31 add_library](https://cmake.org/cmake/help/v3.31/command/add_library.html)：STATIC/SHARED构建目标。

## 45.11 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 45`，需g++、ar与Python ctypes，使用CPU。

<!-- CODE:exercises/07-extra/45_cpp_engineering.py START -->
```python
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
```
<!-- CODE:exercises/07-extra/45_cpp_engineering.py END -->

<!-- OUTPUT:exercises/07-extra/outputs/45_cpp_engineering.txt START -->
```text
g++ (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0
static-linked: dot=32 virtual=7 destroyed=1 constexpr=10 const_checks=passed
shared-linked: dot=32 virtual=7 destroyed=1 constexpr=10 const_checks=passed
C ABI ctypes call: dot=32
compiler rejected: write through pointer-to-const
compiler rejected: rebind const pointer
compiler rejected: wrong override signature
CMakeLists.txt generated for equivalent targets; CMake configure/build not executed
CPU编译与链接功能实验，无虚函数/模板性能排名。产物保留在 .exercise-artifacts/45-cpp/ 新子目录。
```
<!-- OUTPUT:exercises/07-extra/outputs/45_cpp_engineering.txt END -->
