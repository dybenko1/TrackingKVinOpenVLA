"""Process-local DNS-over-HTTPS fallback for broken Xet CDN resolver entries.

This never edits /etc/hosts or host/container resolver configuration. It is
installed only by the LIBERO data preparation worker and only for the listed
download hosts; all other lookups use the original system resolver.
"""
from __future__ import annotations
import json, socket, threading, time
from urllib.parse import urlencode
from urllib.request import urlopen

TARGETS={'hf-mirror.com','cas-bridge.xethub.hf.co','us.aws.cdn.hf.co'}
_original=socket.getaddrinfo
_cache={};_lock=threading.Lock()

def _addresses(host):
 now=time.time()
 with _lock:
  cached=_cache.get(host)
  if cached and cached[0]>now:return cached[1]
 params=urlencode({'name':host,'type':'A'})
 req=urlopen('https://dns.google/resolve?'+params,timeout=8)
 doc=json.loads(req.read().decode())
 ips=[x['data'] for x in doc.get('Answer',[]) if x.get('type')==1]
 if not ips:raise socket.gaierror(f'DoH returned no IPv4 records for {host}: {doc.get("Status")}')
 with _lock:_cache[host]=(now+30,ips)
 return ips

def install():
 if getattr(socket.getaddrinfo,'_e3_doh',False):return
 def getaddrinfo(host,port,family=0,type=0,proto=0,flags=0):
  name=host.decode() if isinstance(host,bytes) else str(host)
  if name.lower().rstrip('.') not in TARGETS:
   return _original(host,port,family,type,proto,flags)
  ips=_addresses(name.lower().rstrip('.'))
  if family not in (0,socket.AF_UNSPEC,socket.AF_INET):
   return _original(host,port,family,type,proto,flags)
  stype=type or socket.SOCK_STREAM
  return [(socket.AF_INET,stype,proto,'',(ip,port)) for ip in ips]
 getaddrinfo._e3_doh=True
 socket.getaddrinfo=getaddrinfo
