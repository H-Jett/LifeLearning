# 第 46 章 OS与网络基础：顺序、完成与消息边界

> 目标：实际运行release/acquire发布、TCP长度帧和Linux sendfile，区分内存顺序、IO持久性与传输协议。

## 46.1 栈、堆与存储期

“局部变量在栈、new在堆”是常见实现直觉，更准确的语言问题是自动、动态、静态和线程存储期。[1]
编译器还可能消除对象、放到寄存器等，不能用变量名推断实际硬件位置。
指针本身的生命周期与所指存储不同；函数返回后访问失效自动对象、vector扩容后用旧data指针都需警惕。
第45章RAII表达所有权，本章不打印地址猜测heap/stack映射。

用户态代码与内核通过syscall等接口交互；read/write/send之类返回值还有各自完成语义。
一次调用返回不等于“所有其他线程看到了数据”或“已经掉电持久化”。

## 46.2 Cache写策略、内存屏障和fsync不是一件事

CPU cache的write-through通常将写更新传播到下层；write-back标脏，随后在替换/clean等条件回写。[2]
这是cache层策略，不是Python文件buffer或文件系统page cache的同义词。
内存屏障约束访问顺序与可见性关系，也不能直接当作写磁盘的命令。[3]

| 机制 | 主要责任 | 不能自动保证 |
|---|---|---|
| cache write policy | cache与下层更新策略 | 应用协议、文件持久性 |
| release/acquire / fence | 规定内存操作间的顺序关系 | 任意线程协调、落盘 |
| Python flush | 将语言层buffer交给底层 | 掉电恢复 |
| fsync | 按OS/存储契约同步文件状态 | 本章已做掉电验证 |

本例文件write、flush、`os.fsync`确实执行。[4]
没有注入掉电、测试目录metadata持久性或存储设备缓存，不能把成功返回当所有故障情景的证明。
CPU cache策略也未实测；这里引用架构定义，避免把IO的“writeback”套到CPU层。

## 46.3 并发发布：atomic标志还需要正确顺序

C++实验有普通int payload和atomic<bool> ready：

```text
producer: payload = 42; ready.store(true, release)
consumer: 等ready.load(acquire)看到true，再读取payload
```

配对的release/acquire使此前写入与后续读取形成相应同步关系。[5]
实验两个真实线程正常join，读到42。
若任意改成relaxed或volatile，不能沿用这条happens-before推导；一次在某CPU上读对也不能证明无数据竞争。
Linux内核屏障有自己的模型和API，不能直接当C++用户态atomic操作的替代。[3][5]

lock-free描述进度保证，不等于“用了atomic、没有mutex就一定更快”。
本机`atomic<bool>.is_lock_free()`报告true，只说明这个atomic实现的属性，
不证明整个带等待的发布程序是wait-free，也没有做吞吐、饥饿或弱内存架构测试。

## 46.4 五层是教学视角，TCP是字节流

常见教学模型按应用、传输、网络、链路、物理分层；具体规范可以采用不同组织。
HTTP/训练通信协议要定义应用消息，TCP提供传输字节流，IP负责网络寻址/传递。[6]
**TCP不保留send调用的消息边界**。[6][7]
一个send可能对应多次recv，多次send也可能一起被读取；正确程序不能靠“本机恰好一次收完”。

本实验协议为4 B网络字节序长度+payload：

```mermaid
flowchart LR
    A["读取恰好4 B header"] --> B["解析长度"] --> C["循环读取指定字节数"] --> D["完整应用帧"]
    D --> A
```

循环还需处理EOF/错误与声明长度上限。本章固定本地测试输入，未实现生产协议的超时/恶意输入处理。
两帧长度13/15 B，发送每次最多5 B、接收payload每次最多3 B，最后都严格还原。
读写chunk是应用设定，不是抓包结果，也不是TCP segment数量。

## 46.5 三次握手建立什么

普通主动建立可画为SYN、SYN+ACK、ACK；双方协商并确认序号等连接状态。[6]

```mermaid
sequenceDiagram
    participant C as Client
    participant S as Server
    C->>S: SYN seq=a
    S->>C: SYN+ACK seq=b, ack=a+1
    C->>S: ACK ack=b+1
```

这是普通握手示意，未展开所有option、重传或其他建立方式。
本章connect/accept确实建立loopback TCP连接，但没有抓包证明某次调用的报文时间线。
连接建好不等于对端应用已完成处理；应用需要自己的请求/完成协议。

## 46.6 sendfile减少哪一类复制

实验创建1 MiB文件，调用Linux `os.sendfile` 把文件fd的指定范围送到socketfd，
处理短发送并检查进度；接收端SHA256与源数据一致。[4]
本次一次sendfile syscall完成1,048,576 B。

发送路径没有先把文件payloadread到Python buffer再send，
但文件准备和接收端仍使用用户态内存；kernel/loopback/硬件内部是否发生复制不由这个API调用单独证明。
“zero-copy”必须说明所减少的复制边界，不能解释成没有CPU、没有kernel或没有任何data movement。
它与GPU RDMA、pinned H2D或NVSHMEM也不是同一个实现。
本例没有NIC、DMA路径或性能对照，不给零拷贝加速倍率。

## 46.7 实验结果与范围

| 检查 | 本机结果 |
|---|---|
| 长度帧拼接/分段 | 两帧13/15 B严格还原 |
| Linux sendfile | 1 MiB、1 syscall、SHA256匹配 |
| C++ release/acquire | 发布值42 |
| atomic<bool>属性 | is_lock_free=true |
| fsync | 实际调用，未做掉电验证 |

程序只用本机socket、线程和CPU编译，正常退出；产物保留在`.exercise-artifacts/46-network/`新子目录。
这些结果支持协议/接口功能，不支持物理网络速度、CPU cache性能或全平台内存顺序结论。

## 46.8 思考题

1. fsync、memory fence与release/acquire各自解决什么问题？
2. 为什么TCP一次send不等于一次recv，也不等于一个应用消息？
3. 实际sendfile成功能否证明全路径没有复制或一定更快？

> 📖 **参考答案**：[Q1](../../qa/46-os-network-qa.md#q1) · [Q2](../../qa/46-os-network-qa.md#q2) · [Q3](../../qa/46-os-network-qa.md#q3)

## 46.9 一手资料

查阅日期：2026-10-12。C++规则与C++17实编译交叉核对，Linux/Python接口见实际日志。

1. [C++ storage duration](https://eel.is/c++draft/basic.stc)：存储期。
2. [Arm AMBA AXI/ACE 规范 IHI0022H](https://developer.arm.com/-/media/Arm%20Developer%20Community/PDF/IHI0022H_amba_axi_protocol_spec.pdf)：末尾术语表的write-through/back定义，仅作架构导读。
3. [Linux kernel memory barriers](https://docs.kernel.org/core-api/wrappers/memory-barriers.html)：内核顺序模型及边界。
4. [Python3.12 os](https://docs.python.org/3.12/library/os.html)：sendfile、fsync。
5. [C++ atomic order](https://eel.is/c++draft/atomics.order)：release/acquire与同步。
6. [RFC9293 TCP](https://www.rfc-editor.org/rfc/rfc9293.html)：字节流、连接建立和可靠传输。
7. [Python socket](https://docs.python.org/3.12/library/socket.html)：recv/send与实际调用契约。

## 46.10 附录：代码与真实输出

本书目录运行 `python scripts/run_exercises.py 46`，需要Linux sendfile、g++和本机loopback。

<!-- CODE:exercises/07-extra/46_os_network.py START -->
```python
"""真实loopback TCP长度帧/sendfile与C++ release/acquire小实验，不测网络速度。"""
import hashlib
import os
from pathlib import Path
import socket
import struct
import subprocess
import threading
import uuid


ATOMICS=r'''#include <atomic>
#include <cassert>
#include <iostream>
#include <thread>
int main() {
    std::atomic<bool> ready{false}; int payload=0, observed=0;
    std::thread consumer([&]{
        while (!ready.load(std::memory_order_acquire)) std::this_thread::yield();
        observed=payload;
    });
    std::thread producer([&]{payload=42; ready.store(true,std::memory_order_release);});
    producer.join(); consumer.join(); assert(observed==42);
    std::cout << "release/acquire published=" << observed
              << " atomic_bool_is_lock_free=" << std::boolalpha << ready.is_lock_free() << "\n";
}
'''


def receive_exact(connection,size,chunk):
    result=bytearray(); calls=0
    while len(result)<size:
        part=connection.recv(min(chunk,size-len(result))); calls+=1
        if not part: raise EOFError('incomplete frame')
        result.extend(part)
    return bytes(result),calls


def main():
    directory=Path('.exercise-artifacts')/'46-network'/uuid.uuid4().hex
    directory.mkdir(parents=True,exist_ok=False)
    payload=bytes(range(256))*4096; source=directory/'payload.bin'
    with source.open('wb') as output:
        output.write(payload); output.flush(); os.fsync(output.fileno())
    expected=hashlib.sha256(payload).hexdigest()
    small=b'frame-one:abc'; next_frame=b'frame-two:defgh'
    records=[]; errors=[]
    with socket.socket() as listener:
        listener.bind(('127.0.0.1',0)); listener.listen(2)
        endpoint=listener.getsockname()
        def server():
            try:
                with listener.accept()[0] as connection:
                    for frame in (small,next_frame):
                        header,header_calls=receive_exact(connection,4,2)
                        size=struct.unpack('!I',header)[0]
                        data,calls=receive_exact(connection,size,3)
                        assert data==frame
                        records.append((size,header_calls,calls))
                with listener.accept()[0] as connection:
                    header,_=receive_exact(connection,4,4)
                    data,calls=receive_exact(connection,struct.unpack('!I',header)[0],8192)
                    assert hashlib.sha256(data).hexdigest()==expected
                    records.append((len(data),calls))
            except Exception as error: errors.append(error)
        thread=threading.Thread(target=server); thread.start()
        with socket.create_connection(endpoint) as connection:
            combined=b''.join(struct.pack('!I',len(data))+data for data in (small,next_frame))
            # 发送分段与接收chunk有意不同，协议按字节长度还原。
            for begin in range(0,len(combined),5): connection.sendall(combined[begin:begin+5])
        send_calls=0
        with socket.create_connection(endpoint) as connection,source.open('rb') as file:
            connection.sendall(struct.pack('!I',len(payload)))
            offset=0
            while offset<len(payload):
                sent=os.sendfile(connection.fileno(),file.fileno(),offset,len(payload)-offset)
                if sent<=0: raise RuntimeError('sendfile made no progress')
                offset+=sent; send_calls+=1
        thread.join()
    if errors: raise errors[0]
    print(f'TCP length frames: sizes={[r[0] for r in records[:2]]}; restored exactly across 5-byte sends/3-byte reads')
    print(f'Linux sendfile: bytes={records[2][0]}, syscall_calls={send_calls}; SHA256 matches source')
    print('recv次数是本应用读取次数，不是TCP包数；loopback无物理NIC吞吐结论')
    (directory/'atomics.cpp').write_text(ATOMICS,encoding='utf-8')
    subprocess.run(['g++','-std=c++17','-O2','-pthread','-save-temps=obj','atomics.cpp','-o','atomics'],
                   cwd=directory,capture_output=True,text=True,check=True)
    result=subprocess.run(['./atomics'],cwd=directory,capture_output=True,text=True,check=True)
    print(result.stdout.strip())
    print('fsync实际调用；未做掉电持久性、CPU缓存层级、弱内存架构或lock-free算法性能测试。')
    print('产物保留在 .exercise-artifacts/46-network/ 新子目录。')


if __name__=='__main__': main()
```
<!-- CODE:exercises/07-extra/46_os_network.py END -->

<!-- OUTPUT:exercises/07-extra/outputs/46_os_network.txt START -->
```text
TCP length frames: sizes=[13, 15]; restored exactly across 5-byte sends/3-byte reads
Linux sendfile: bytes=1048576, syscall_calls=1; SHA256 matches source
recv次数是本应用读取次数，不是TCP包数；loopback无物理NIC吞吐结论
release/acquire published=42 atomic_bool_is_lock_free=true
fsync实际调用；未做掉电持久性、CPU缓存层级、弱内存架构或lock-free算法性能测试。
产物保留在 .exercise-artifacts/46-network/ 新子目录。
```
<!-- OUTPUT:exercises/07-extra/outputs/46_os_network.txt END -->
