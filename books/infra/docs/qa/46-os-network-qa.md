# 第 46 章思考题参考答案

<a id="q1"></a>
## Q1：fsync与内存顺序机制有何不同？

fsync按OS/存储契约同步文件，内存屏障和atomic顺序用于规定内存访问关系。
release/acquire需要相应配对才能建立同步，不是任意线程广播，也不是落盘。

<a id="q2"></a>
## Q2：为什么send/recv/应用消息不相同？

TCP传字节流，应用调用与内核分段/缓冲独立。需长度、分隔或其他消息协议，
并循环处理短读/EOF。实验的chunk和recv次数不代表TCP包数。

<a id="q3"></a>
## Q3：sendfile成功证明什么？

本例文件到socket功能和字节完整性通过，发送端不用Python先read再send。
不证明kernel/接收/硬件零复制，也未提供性能对照或物理网络结果。
