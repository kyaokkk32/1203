"""Receive a fixed sequence of 400-byte packets and buffer an incomplete batch."""
import struct
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"adaptive_local_hyperprior_pilot"))
from compact_codec import Cursor,CFRAME,U16,DELTAS,parse_compact
HEADER=struct.Struct('>HHHH')

def complete_prefix(data):
    cursor=Cursor(data)
    try:
        cursor.take(CFRAME.size)
        zlen,ylen=cursor.varint(),cursor.varint()
        cursor.take(zlen+ylen)
    except AssertionError:
        return b''
    end=cursor.off
    while cursor.off<len(data):
        try:
            nc,nr=cursor.varint(),cursor.varint()
            assert 0<=nc<=512 and 0<nr<=2048
            for _ in range(nc):
                cursor.take(3)
                cursor.take(cursor.varint())
            for _ in range(nr):
                word=U16.unpack(cursor.take(2))[0]
                code=word>>12
                assert code<len(DELTAS)
                if not code:cursor.varint()
                cursor.varint()
                cursor.take(cursor.varint())
        except AssertionError:
            break
        end=cursor.off
    return data[:end]

def received_payload(packets,count):
    assert len(packets)%400==0
    count=min(count,len(packets)//400)
    chunks=[]
    expected_total=len(packets)//400
    for i in range(count):
        index,total,size,flags=HEADER.unpack_from(packets,i*400)
        assert (index,total,flags)==(i,expected_total,0) and 0<size<=392
        chunks.append(packets[i*400+8:i*400+8+size])
    return b''.join(chunks)
