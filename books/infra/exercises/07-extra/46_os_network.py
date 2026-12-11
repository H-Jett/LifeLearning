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
