using System;
using System.Collections.Generic;
using System.Linq;
using Machine = Takoyaki_TakoyakiMachine;
using Phase = Takoyaki_TakoyakiMachine.TakoyakiProcessType;

public static partial class EngineAgent
{
    static readonly int sliceCost=ReadInt("SUSHI_SLICE_COST",0);
    static readonly int emptySlabValue=ReadInt("SUSHI_EMPTY_SLAB",0);
    static readonly int stockoutPrep=ReadInt("SUSHI_STOCKOUT_PREP",0);
    static readonly int turnover=ReadInt("SUSHI_TURNOVER",0);
    static readonly int[] liveNeeded=new int[7];
    static double[,] nextDemand;
    static bool blockedNow, shortagePrep, waitedBlocked;
    static int shortageWindows, shortageCuts, longVisits, longestVisit;
    static float lastScan=float.PositiveInfinity;
    static double shortageTime, shortageIdle;

    static void ReadTicketDemand(Machine m,int[] total,int[] next=null,bool[] valid=null,int[,] counts=null)
    {
        Array.Clear(total,0,total.Length);
        var tickets=Takoyaki_Define.OM.PlayerOrders[0].orders;
        for (int i=0;i<tickets.Length;i++)
        {
            var t=tickets[i];
            var box=m.BoxManager.Boxes[i];
            if (next!=null) next[i]=-1;
            if (!t.IsEnableOrder || t.Orderlist==null || box.IsMaxPutOn || box.PutOnTakoCount>=t.Orderlist.Length) continue;
            if (valid!=null) valid[i]=true;
            if (next!=null) next[i]=(int)t.Orderlist[box.PutOnTakoCount].baseType;
            var missing=new List<Takoyaki_Order.OrderData>(t.Orderlist);
            var onPlate=(IEnumerable<Takoyaki_TakoyakiBall>)servedField.GetValue(box);
            if (onPlate!=null) foreach (var piece in onPlate)
            {
                if (piece==null) continue;
                int slot=missing.FindIndex(item=>item.CheckSame(piece));
                if (slot>=0) missing.RemoveAt(slot);
            }
            foreach (var item in missing)
            {
                int f=(int)item.baseType;
                total[f]++;
                if (counts!=null) counts[i,f]++;
            }
        }
    }

    static bool CanSupply(Machine m,int[] demand)
    {
        var slices=KitchenLink.ReadFillets(m);
        bool space=Array.IndexOf(slices,null)>=0;
        for (int f=0;f<demand.Length;f++)
        {
            if (demand[f]==0 || ((f==3 || f==4) && !m.NoriDish.CheckStock())) continue;
            if (Fillets(m,f)>0) return true;
            var raw=m.Topping.GetToppingBlock(f);
            var board=m.CuttingBoard.ToppingBlock;
            if ((f>=3 || space) && ((raw!=null && raw.CheckStockNum()>0) ||
                (board!=null && (int)board.YakitoriType==f && board.CheckStockNum()>0))) return true;
        }
        return false;
    }

    static void ObservePrep(Machine m,float time,int count)
    {
        if(lastTime>=0 && blockedNow)
        {
            shortageTime+=Math.Max(0,lastTime-time);
            if(waitedBlocked) shortageIdle+=Math.Max(0,lastTime-time);
            if (shortagePrep && count>lastFilletCount)
            {
                shortageCuts+=count-lastFilletCount;
                UnityEngine.Debug.Log("SUSHI shortage-cut "+Number(time)+"|"+activeFish+"|"+string.Join(",",liveNeeded)+"|"+count);
            }
        }
        waitedBlocked=false;
        if (lastScan-time<.10f && count==lastFilletCount) return;
        lastScan=time;
        ReadTicketDemand(m,liveNeeded);
        var phase=m.CurrentProcessType;
        bool choosing=phase==Phase.ToppingCase || phase==Phase.Topping || phase==Phase.CuttingBoard || phase==Phase.Make;
        bool blocked=choosing && m.Ohitsu.CheckStock() && liveNeeded.Any(n=>n>0) && !CanSupply(m,liveNeeded);
        if (blocked && !blockedNow) shortageWindows++;
        blockedNow=blocked;
    }

    static bool AnotherSlice(Machine m,int fish,int ready,int space,float time)
    {
        if (ready==0) return true;
        int rice=KitchenLink.RiceCount(m);
        int missing=liveNeeded[fish]-ready;
        double benefit=missing>0 ? 1.25+.12*Math.Min(3,missing-1) : 0;
        if (missing<=0 && nextDemand!=null && time>10)
            benefit=SurplusProbability(nextDemand,fish,-missing,time>25);
        var slab=m.CuttingBoard.ToppingBlock;
        if (emptySlabValue>0 && slab!=null && slab.CheckStockNum()==1 && nextDemand!=null && time>8)
        {
            double future=SurplusProbability(nextDemand,fish,Math.Max(0,-missing),time>25);
            benefit+=emptySlabValue*.01*future;
        }
        double cost=sliceCost/100.0 + .06*ready;
        if (ready>=rice) cost+=.90;
        if (space<=reserveSlots+1 && missing<=0) cost+=.7;
        if (time<2.0*(ready+1)+.6) cost+=1.3;
        if (time<8 && targetPlate>=0 && m.BoxManager.Boxes[targetPlate].PutOnTakoCount==2) cost+=1.25;
        return benefit>cost;
    }
}
