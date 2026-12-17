"""Process-backed environment for the actual game, one local connection per instance."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import secrets
import socket
import threading
import time
import uuid
from trial import run

ACTIONS=("wait","up","right","left","down","press_z","press_x","hold_z")
ROOT=Path(__file__).resolve().parents[1]

class KitchenEnv:
    def __init__(self,worker,visible=False,period_ms=600,paired=False,guide_weights=None,menu=None):
        self.worker=Path(worker)
        self.visible=visible
        self.period_ms=period_ms
        self.paired=paired
        self.menu=menu
        self.guide_weights=guide_weights
        self.pool=ThreadPoolExecutor(max_workers=1)
        self.future=self.conn=self.stream=None
        self.stop=threading.Event()
        self.done=True

    def reset(self,seed):
        if self.future is not None:
            raise RuntimeError("Complete or close the running episode before reset")
        self.stop.clear()
        self.received=self.sent=0
        self.out=ROOT/"captures"/"kitchen"/uuid.uuid4().hex
        token=secrets.token_hex(24)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1",0))
            listener.listen(1)
            listener.settimeout(.25)
            settings=dict(SUSHI_PORT=str(listener.getsockname()[1]),SUSHI_TOKEN=token,
                          SUSHI_POLICY="joint_learned" if self.guide_weights is not None else "joint_rule",
                          SUSHI_PERIOD_MS=str(self.period_ms),SUSHI_EXPLORE="0")
            if self.guide_weights is not None:
                settings["SUSHI_WEIGHTS"]=",".join(map(str,self.guide_weights))
            if self.menu is not None:
                from menu_learn import menu_settings
                p=self.menu
                settings.update(menu_settings(p["weights"],p["strict"],p["stocks"],p["reserve_slots"],p.get("schedule")))
            self.future=self.pool.submit(run,self.worker,self.out,seed,0,self.visible,False,self.paired,settings,self.stop)
            deadline=time.monotonic()+90
            while time.monotonic()<deadline:
                if self.future.done():
                    self.future.result()
                    raise RuntimeError("Unity closed before reset")
                try:
                    self.conn,_=listener.accept()
                    break
                except TimeoutError:
                    pass
            else:
                raise TimeoutError("Unity did not connect")
        self.conn.settimeout(30)
        self.conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        self.stream=self.conn.makefile("rb")
        if self._line()!=token:
            raise PermissionError("Unexpected local player")
        self.names=self._line().split(",")
        self.episode_score=0
        self.done=False
        obs,_,_,_,info=self._receive()
        return obs,info

    def _line(self):
        raw=self.stream.readline(65536)
        self.received+=len(raw)
        if not raw.endswith(b"\n"):
            if not raw and self.future is not None:
                self.future.result(timeout=10)
            raise EOFError("Incomplete Unity observation")
        return raw.decode("utf-8").strip()

    def _receive(self):
        key,values=self._line().split("|",1)
        if key=="END":
            score=int(values)
            self.done=True
            self.result=self.future.result(timeout=30)
            self.future=None
            if score!=self.result["score"]:
                raise ValueError("Terminal score differs from game log")
            self.stream.close()
            self.conn.close()
            self.stream=self.conn=None
            obs=dict(self.obs,score=score,time_ms=0)
            info={"terminal":True}
        else:
            vals=list(map(int,values.split(",")))
            if len(vals)!=len(self.names):
                raise ValueError("Unexpected state dimensions")
            obs=dict(zip(self.names,vals))
            score=obs["score"]
            info={"guide":int(key)}
        reward=score-self.episode_score
        self.episode_score=score
        self.obs=obs
        return obs,reward,self.done,False,info

    def step(self,action):
        if self.done or not 0<=action<len(ACTIONS):
            raise ValueError("Invalid action or terminal episode")
        raw=f"{action}\n".encode("ascii")
        self.conn.sendall(raw)
        self.sent+=len(raw)
        return self._receive()

    def close(self):
        self.stop.set()
        if self.stream: self.stream.close()
        if self.conn: self.conn.close()
        self.pool.shutdown(wait=True,cancel_futures=True)

    def __enter__(self): return self
    def __exit__(self,*exc): self.close()
