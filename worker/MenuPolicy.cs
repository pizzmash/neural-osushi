using System;
using System.Collections.Generic;
using System.Linq;
using System.Globalization;
using Machine = Takoyaki_TakoyakiMachine;
using Phase = Takoyaki_TakoyakiMachine.TakoyakiProcessType;
using Fish = Takoyaki_Define.YakitoriType;

// Scores ingredient/customer pairs using only current orders, stock and cursor positions.
public static partial class EngineAgent
{
    static readonly double[] menuWeights = (Environment.GetEnvironmentVariable("SUSHI_MENU") ??
        "5,1,1,1,0.3,0.2,0.1,0.2,1,2,0.7").Split(',').Select(v=>double.Parse(v,CultureInfo.InvariantCulture)).ToArray();
    static readonly bool strictMenu = Environment.GetEnvironmentVariable("SUSHI_STRICT") == "1";
    static readonly double[] stockWeights = (Environment.GetEnvironmentVariable("SUSHI_STOCK_WEIGHTS") ?? "0,0,0,0").Split(',').Select(v=>double.Parse(v,CultureInfo.InvariantCulture)).ToArray();
    static readonly int reserveSlots = Math.Max(0,Math.Min(2,ReadInt("SUSHI_RESERVE_SLOTS",2)));
    static readonly int ricePlan = ReadInt("SUSHI_RICE_PLAN",0);
    static readonly int lastRawPriority = ReadInt("SUSHI_LAST_RAW",0);
    static readonly int lastNoriPriority = ReadInt("SUSHI_LAST_NORI",0);
    static readonly bool avoidNori = ReadInt("SUSHI_AVOID_NORI",0)>0;
    static readonly bool quickReturn = ReadInt("SUSHI_QUICK_RETURN",0)>0;
    static readonly int refillWork = ReadInt("SUSHI_REFILL_WORK",0);
    static readonly int finishWindow = ReadInt("SUSHI_FINISH_WINDOW",0);
    static readonly int forecast = ReadInt("SUSHI_FORECAST",0);
    // Counts of accepted integer draws before ticket-level rejection sampling.
    static readonly int[] drawWeights={24,25,25,10,10,20,21};
    static readonly int[] forecastTargets=new int[3];
    static readonly int batchLimit=ReadInt("SUSHI_BATCH_LIMIT",0);
    static int wetVisits, wetSingles, wetBatches, repeatSingles, wetPieces;
    static int visitFish=-1, visitStart, previousFish=-1, previousCuts, previousServed;
    static readonly int[] servedByFish=new int[7];
    static bool inVisit;
    static float riceEmptyAt, refilledAt = -1;
    static double stagedSeconds, firstServeSeconds;
    static int recoveredRefills, lateBonuses, latePoints, lateServes;
    static bool staged;

    public static void RecordPoints(int points)
    {
        ProbeMark("credit_call",points);
        if (strategy != "menu" || finished || Takoyaki_Define.GM.CurrentGameTime > 20f) return;
        latePoints += points;
        if (points == 100) lateBonuses++;
    }

    static bool StageForRice(Machine machine)
    {
        if (refillWork == 0 || machine.Ohitsu.CheckStock() || !machine.Ohitsu.IsMakingItSumeshi) return false;
        if (refillWork==4 && riceEmptyAt-lastTime>=7.75f) return false;
        staged = true;
        return true;
    }

    static bool wasNoriBlocked, noriReconsidered;
    static int wetCuts, shortcuts, shortcutFrom, shortcutsFromInterior, noriOverlap;
    static readonly int[] rawOverlap = new int[7];
    static bool shortcutPending;
    static double noriWait;
    static bool prepping, leavingBoard;
    static bool justReturned;
    static float lastTime = -1f;
    static bool wasRefilling, wasWaitingMake, wasCutting, wasEmptyRaw;
    static int lastFilletCount, preparedRefill, lastCutAttempts;
    static double refillSeconds, waitingMakeSeconds, cuttingSeconds, rawEmptySeconds;

    static void Account(Machine m,float time)
    {
        bool refill=m.Ohitsu.IsMakingItSumeshi && !m.Ohitsu.CheckStock();
        int current=KitchenLink.ReadFillets(m).Count(p=>p!=null);
        ObservePrep(m,time,current);
        bool atCuttingBoard=m.CurrentProcessType==Phase.CuttingBoard;
        if (atCuttingBoard && !inVisit)
        {
            boardStock=-1;
            visitStart=current;
            visitFish=refill || !m.Ohitsu.CheckStock() ? -1 : activeFish;
        }
        else if (!atCuttingBoard && inVisit)
        {
            int cut=current-visitStart;
            if (visitFish>=0 && cut>0)
            {
                wetVisits++;
                if (cut>=4)
                {
                    longVisits++;
                    UnityEngine.Debug.Log("SUSHI long-visit "+Number(time)+"|"+visitFish+"|"+cut+"|"+KitchenLink.RiceCount(m)+"|"+liveNeeded[visitFish]);
                }
                longestVisit=Math.Max(longestVisit,cut);
                wetPieces+=cut;
                if (cut==1) wetSingles++;
                else wetBatches++;
                if (visitFish==previousFish && previousCuts==1 && servedByFish[visitFish]>previousServed)
                    repeatSingles++;
                previousFish=visitFish; previousCuts=cut; previousServed=servedByFish[visitFish];
            }
            else previousFish=-1;
        }
        inVisit=atCuttingBoard;
        if (refill && !wasRefilling) {riceEmptyAt=time; previousFish=-1;}
        if (shortcutPending)
        {
            if (m.CurrentProcessType==Phase.ToppingCase) { shortcuts++; if(shortcutFrom%5!=0) shortcutsFromInterior++; }
            shortcutPending=false;
        }
        if (lastTime>=0)
        {
            double dt=Math.Max(0,lastTime-time);
            if(wasRefilling) refillSeconds+=dt;
            if(wasWaitingMake) waitingMakeSeconds+=dt;
            if(staged) stagedSeconds+=dt;
            if(wasCutting) cuttingSeconds+=dt;
            if(wasEmptyRaw) rawEmptySeconds+=dt;
            if(wasNoriBlocked) noriWait+=dt;
            if(!wasRefilling && current>lastFilletCount) wetCuts+=current-lastFilletCount;
            if(wasRefilling && current>lastFilletCount) preparedRefill+=current-lastFilletCount;
        }
        if (wasRefilling && !refill) refilledAt=time;
        staged=false;
        lastTime=time; lastFilletCount=current; wasRefilling=refill;
        wasWaitingMake=refill && m.CurrentProcessType==Phase.Make;
        wasCutting=refill && m.CurrentProcessType==Phase.CuttingBoard;
        wasEmptyRaw=m.Topping.IsRestocking;
        var onBoard=m.CuttingBoard.ToppingBlock;
        wasNoriBlocked=m.CurrentProcessType==Phase.Make && !m.NoriDish.CheckStock() &&
            onBoard!=null && (int)onBoard.ToppingType==1 && m.Ohitsu.CheckStock();
        if (m.NoriDish.CheckStock()) noriReconsidered=false;
    }

    public static void MenuMetrics()
    {
        if(strategy!="menu") return;
        UnityEngine.Debug.Log("SUSHI prep "+longVisits+"|"+longestVisit+"|"+shortageWindows+"|"+Number(shortageTime)+"|"+shortageCuts+"|"+Number(shortageIdle));
        UnityEngine.Debug.Log("SUSHI batches "+wetVisits+"|"+wetSingles+"|"+wetBatches+"|"+repeatSingles+"|"+wetPieces);
        UnityEngine.Debug.Log("SUSHI endgame "+Number(stagedSeconds)+"|"+lateBonuses+"|"+latePoints+"|"+
            lateServes+"|"+Number(firstServeSeconds)+"|"+recoveredRefills);
        UnityEngine.Debug.Log("SUSHI scheduling "+Number(noriWait)+"|"+wetCuts+"|"+shortcuts+"|"+
            shortcutsFromInterior+"|"+noriOverlap+"|"+string.Join(",",rawOverlap.Select(x=>x.ToString()).ToArray()));
        UnityEngine.Debug.Log("SUSHI inventory "+Number(refillSeconds)+"|"+Number(waitingMakeSeconds)+"|"+
            Number(cuttingSeconds)+"|"+preparedRefill+"|"+Number(rawEmptySeconds)+"|"+lastCutAttempts+"|"+lastFilletCount);
    }

    static bool selectMenu = true;
    static int prepTarget;
    static int[] needed = new int[7];

    public static void RecordServing(Takoyaki_TakoBox box)
    {
        int slot=box.PutOnTakoCount-1;
        var ticket=Takoyaki_Define.OM.PlayerOrders[0].orders[box.PosNo];
        var served=(List<Takoyaki_TakoyakiBall>)servedField.GetValue(box);
        if (slot<0 || served==null || slot>=served.Count || served[slot]==null) return;
        int mark=ticket.SameDataList[slot];
        var piece=served[slot];
        ProbeMark("evaluated",4*box.PosNo+slot);
        if(strategy=="menu")
        {
            var machine=Takoyaki_Define.PM.Players[0].Machine;
            float time=Takoyaki_Define.GM.CurrentGameTime;
            if (time<=20f) lateServes++;
            if (refilledAt>=0) { firstServeSeconds+=refilledAt-time; recoveredRefills++; refilledAt=-1; }
            int f=(int)piece.YakitoriType;
            servedByFish[f]++;
            if(machine.NoriDish.IsRestock && f!=3 && f!=4) noriOverlap++;
            var flags=KitchenLink.Restocks(machine);
            for(int i=0;i<flags.Length;i++) if (flags[i] && f!=i) rawOverlap[i]++;
        }
        UnityEngine.Debug.Log("SUSHI served "+Number(Takoyaki_Define.GM.CurrentGameTime)+"|"+box.PosNo+
            "|"+slot+"|"+(int)piece.YakitoriType+"|"+mark);
    }

    static int Fillets(Machine m,int f)
    {
        var pieces = KitchenLink.ReadFillets(m);
        return pieces.Count(b=>b!=null && (int)b.YakitoriType==f);
    }

    // Probability that the next new ticket needs a first or second surplus slice.
    // The remaining active tickets constrain each draw, including their already served pieces.
    static void TicketProbabilities(int slot, double probability, int[] active, int[] ticket, double[,] demand)
    {
        if (slot==3)
        {
            for (int f=0;f<demand.GetLength(0);f++)
                for (int n=0;n<ticket[f];n++) demand[f,n]+=probability;
            return;
        }
        int total=0;
        for (int f=0;f<7;f++)
            if (active[f]+ticket[f]<5 && ticket[f]<2) total+=drawWeights[f];
        for (int f=0;f<7;f++)
        {
            if (active[f]+ticket[f]>=5 || ticket[f]>=2) continue;
            ticket[f]++;
            TicketProbabilities(slot+1,probability*drawWeights[f]/total,active,ticket,demand);
            ticket[f]--;
        }
    }

    static double[,] ForecastDemand(Machine m)
    {
        if (forecast<0)
        {
            // Matched control: three independent draws from seven equally likely ingredients.
            var uniform=new double[3,2];
            for (int f=0;f<3;f++) { uniform[f,0]=127.0/343; uniform[f,1]=19.0/343; }
            return uniform;
        }
        var orders=Takoyaki_Define.OM.PlayerOrders[0].orders;
        int openSlot=Array.FindIndex(orders,t=>!t.IsEnableOrder);
        // Approximate which slot opens next by how many pieces it already has.
        int replace=openSlot;
        if (replace<0)
        {
            replace=0;
            for(int i=1;i<orders.Length;i++)
                if(m.BoxManager.Boxes[i].PutOnTakoCount>m.BoxManager.Boxes[replace].PutOnTakoCount) replace=i;
        }
        var active=new int[7];
        for (int i=0;i<orders.Length;i++)
            if (i!=replace && orders[i].IsEnableOrder && orders[i].Orderlist!=null)
                foreach(var item in orders[i].Orderlist) active[(int)item.baseType]++;
        var demand=new double[3,2];
        TicketProbabilities(0,1,active,new int[7],demand);
        return demand;
    }

    static double SurplusProbability(double[,] demand,int fish,int surplus,bool twoTickets)
    {
        double first=demand[fish,0], second=demand[fish,1];
        if (!twoTickets) return surplus<2 ? demand[fish,surplus] : 0;
        // Approximate a second future ticket by the same conditional marginal.
        double zero=1-first, one=first-second;
        switch(surplus)
        {
            case 0: return 1-zero*zero;
            case 1: return 1-zero*zero-2*zero*one;
            case 2: return 2*one*second+second*second;
            case 3: return second*second;
            default: return 0;
        }
    }

    static void PlanMenu(Machine m, float time)
    {
        if (NetworkMenu && !askingTeacher)
        {
            if (time<=waitUntil) StrategicMenu(m,time,correctionLabels ? TeacherLabel(m,time) : -1);
            return;
        }
        var tickets = Takoyaki_Define.OM.PlayerOrders[0].orders;
        var boxes = m.BoxManager.Boxes;
        var counts = new int[4,7];
        var next = new int[4];
        var valid = new bool[4];
        ReadTicketDemand(m,needed,next,valid,counts);
        double best=double.NegativeInfinity;
        int board=m.CuttingBoard.ToppingBlock==null ? -1:(int)m.CuttingBoard.ToppingBlock.YakitoriType;
        int freeSlots=KitchenLink.ReadFillets(m).Count(piece=>piece==null);
        int rice=KitchenLink.RiceCount(m);
        int nori=KitchenLink.NoriCount(m);
        int availableFollowups=needed.Sum();
        var finishValue = new double[4];
        if (finishWindow > 0 && time <= finishWindow)
        {
            for (int i=0; i<4; i++)
            {
                if (!valid[i]) continue;
                int placed=boxes[i].PutOnTakoCount;
                int left=tickets[i].Orderlist.Length-placed;
                double seconds=1.7*left+.35;
                int noriNeeded=counts[i,3]+counts[i,4];
                if (noriNeeded>nori) seconds+=3;
                if (left>rice) seconds+=rice==0 ? Math.Max(0,8-(riceEmptyAt-time)) : 8;
                for (int f=0;f<7;f++)
                {
                    int missing=counts[i,f];
                    if (missing==0) continue;
                    int ready=Fillets(m,f);
                    int toPrepare=Math.Max(0,missing-ready);
                    if (f<3) seconds+=.65*toPrepare;
                    var raw=m.Topping.GetToppingBlock(f);
                    if (toPrepare>(raw==null ? 0 : raw.CheckStockNum())) seconds+=3;
                }
                // Prefer a payable bonus, including when just one more delivery fits before timeout.
                if (seconds <= time+.45f) finishValue[i]=16.0/seconds + 2.5*placed;
            }
        }
        for (int f=0;f<7;f++)
        {
            int stock=Fillets(m,f);
            var raw=m.Topping.GetToppingBlock(f);
            if (reserveSlots>0 && f<3 && stock==0 && freeSlots==0) continue;
            if (stock==0 && (raw==null || raw.CheckStockNum()<=0) && board!=f) continue;
            for(int i=0;i<4;i++)
            {
                if (!valid[i] || (strictMenu && counts[i,f]==0)) continue;
                int placed=boxes[i].PutOnTakoCount;
                double score=menuWeights[0]*(counts[i,f]>0 ? 1:0) + menuWeights[1]*(next[i]==f ? 1:0)
                    +menuWeights[2]*(stock>0 ? 1:0) +menuWeights[3]*(board==f ? 1:0)
                    +menuWeights[4]*placed -menuWeights[5]*Math.Abs(i-m.BoxManager.CursorPosIdx)
                    -menuWeights[6]*(stock>0 ? 0:Math.Abs(f-m.Topping.CursorPosIdx))
                    +menuWeights[7]*Math.Min(3,needed[f]) +menuWeights[8]*(f>=3 ? 1:0);
                if (stock==0 && raw!=null && raw.CheckStockNum()==1) score-=stockWeights[0];
                if (stock==0 && f<3 && m.Ohitsu.IsMakingItSumeshi) score+=stockWeights[1];
                bool gunkan=f==3 || f==4;
                if (gunkan && !m.NoriDish.CheckStock()) score-=avoidNori ? 100:3;
                if (time>8 && f>=3 && raw!=null && raw.CheckStockNum()==1 && availableFollowups>needed[f])
                    score+=lastRawPriority;
                if (time>8 && gunkan && nori==1 && availableFollowups>needed[3]+needed[4])
                    score+=lastNoriPriority;
                if (refillWork>=3 && rice>0 && f<3)
                {
                    // Spend ready slices before the next refill frees time to replace them.
                    if (stock>0) score+=rice<=4 ? 2.2 : 1.0;
                    else if (rice<=4) score-=2.0;
                }
                if (turnover>0 && time>finishWindow)
                    score+=turnover*.55*placed + (placed==2 ? turnover*.55 : 0);
                score+=finishValue[i];
                if (score>best) {best=score;activeFish=f;targetPlate=i;}
            }
        }
        prepping=false;
        shortagePrep=false;
        // The measured empty-rice interval is about eight game seconds. Leave time to get back to serving.
        float refillElapsed=riceEmptyAt-time;
        bool timeForPrep=ricePlan==0 ? !justReturned : refillElapsed<(refillWork>=3 ? 7.55f : refillWork==2 ? 7.15f : 6.5f);
        bool prepPays=refillWork>=3 ? time>Math.Max(0,8-refillElapsed)+2.3f : time>10;
        bool rawWindow=stockoutPrep>0 && rice>0 && availableFollowups>0 && !m.Topping.IsRestocking &&
            !CanSupply(m,needed) && time>4;
        bool riceWindow=timeForPrep && prepPays && m.Ohitsu.IsMakingItSumeshi && !m.Ohitsu.CheckStock();
        if (stockWeights.Length>2 && stockWeights[2]>0 && (riceWindow || rawWindow))
        {
            double priority=double.NegativeInfinity;
            var likelihood=forecast!=0 ? ForecastDemand(m) : null;
            for (int f=0;f<3;f++)
            {
                var block=m.Topping.GetToppingBlock(f);
                int ready=Fillets(m,f);
                int refillTarget=ricePlan==0 ? Math.Min(5,Math.Max(1,needed[f]+1)) : Math.Min(5,Math.Max(2,needed[f]+2));
                if (refillWork>=2) refillTarget=Math.Min(6,Math.Max(3,needed[f]+3));
                double value=needed[f]-ready - .20*Math.Abs(m.Topping.CursorPosIdx-f);
                if (likelihood!=null)
                {
                    int goal=needed[f];
                    // Both thresholds are selected using scored development episodes.
                    double cutoff=Math.Abs(forecast)==1 ? .18 : .055;
                    bool twoTickets=refillWork>=3 && time>22;
                    if (time>15)
                        for (int n=0;n<(twoTickets ? 4:2);n++)
                            if (SurplusProbability(likelihood,f,n,twoTickets)>=cutoff) goal++;
                    forecastTargets[f]=Math.Min(8,goal);
                    refillTarget=forecastTargets[f];
                    int surplus=ready-needed[f];
                    value=(surplus<0 ? 2-surplus : SurplusProbability(likelihood,f,surplus,twoTickets))
                        -.035*Math.Abs(m.Topping.CursorPosIdx-f);
                }
                if(block==null || block.CheckStockNum()<=0 || ready>=refillTarget
                    || freeSlots<=reserveSlots) continue;
                if(value>priority) {priority=value; activeFish=f; prepping=true;}
            }
            if(prepping) { best=0; shortagePrep=rawWindow; }
        }
        justReturned=false;
        prepTarget=time<12f ? 1:Math.Max(1,Math.Min(8,(int)Math.Round(menuWeights[9]+menuWeights[10]*needed[activeFish])));
        if (ricePlan>0)
        {
            if (prepping) prepTarget=refillWork>=2 ? Math.Min(6,Math.Max(3,needed[activeFish]+3)) : Math.Min(5,Math.Max(2,needed[activeFish]+2));
            else if(rice>0)
            {
                int limit=ricePlan==1 ? 1 : (rice<=4 ? 1 : (rice<=8 ? 2 : 3));
                prepTarget=Math.Min(prepTarget,limit);
            }
        }
        if (prepping && forecast!=0) prepTarget=forecastTargets[activeFish];
        if (batchLimit>0 && !prepping && rice>=2 && activeFish<3 && needed[activeFish]>=2)
        {
            int cap=batchLimit==4 ? 3 : batchLimit;
            int availableRice=batchLimit==4 ? rice-1 : rice;
            int pieces=Math.Min(needed[activeFish],Math.Min(cap,availableRice));
            bool lastBonus=targetPlate>=0 && targetPlate<valid.Length && valid[targetPlate] && boxes[targetPlate].PutOnTakoCount==2 && time<7;
            if (time>2.0*pieces+.5 && !lastBonus)
                prepTarget=Math.Max(prepTarget,pieces);
        }
        if (sliceCost>0 && !prepping && activeFish<3 && rice>0 && Fillets(m,activeFish)==0)
            nextDemand=ForecastDemand(m);
        selectMenu=double.IsNegativeInfinity(best);
        if ((collectStrategy || eventDataset) && !askingTeacher) StrategicMenu(m,time,selectMenu ? 31 : prepping ? 28+activeFish : 4*activeFish+targetPlate);
        if (!selectMenu && !askingTeacher)
            UnityEngine.Debug.Log("SUSHI menu "+Number(time)+"|"+activeFish+"|"+targetPlate+"|"+prepTarget+"|"+Takoyaki_Define.PM.GetAllUserRecordArray(true)[0]);
    }

    static string MenuAction(Machine m,float time)
    {
        var phase=m.CurrentProcessType;
        if (lean && NetworkMenu && !correctionLabels)
        {
            // Maintain the same policy inputs while omitting per-frame analytics from training runs.
            bool refill=m.Ohitsu.IsMakingItSumeshi && !m.Ohitsu.CheckStock();
            if (refill && !wasRefilling) riceEmptyAt=time;
            bool board=phase==Phase.CuttingBoard;
            if (board && !inVisit)
            {
                visitStart=KitchenLink.ReadFillets(m).Count(piece=>piece!=null);
                boardStock=-1;
            }
            inVisit=board; wasRefilling=refill; lastTime=time;
        }
        else Account(m,time);
        if (leavingBoard) { if (phase==Phase.CuttingBoard) return "X"; leavingBoard=false; selectMenu=true; }
        if (shortagePrep && !blockedNow)
        {
            shortagePrep=false;
            prepping=false;
            selectMenu=true;
            if (phase==Phase.CuttingBoard) { leavingBoard=true; return "X"; }
        }
        if (!NetworkMenu && prepping && !shortagePrep && !m.Ohitsu.IsMakingItSumeshi && (phase==Phase.ToppingCase || phase==Phase.Topping)) {prepping=false;selectMenu=true;justReturned=true;}
        if (phase==Phase.Wait) {selectMenu=true;return "WAIT";}
        if (!NetworkMenu && avoidNori && !noriReconsidered && phase==Phase.Make && m.Ohitsu.CheckStock() &&
            !m.NoriDish.CheckStock() && (activeFish==3 || activeFish==4))
        {
            noriReconsidered=true;
            selectMenu=true;
        }
        if (selectMenu && (phase==Phase.ToppingCase || phase==Phase.Topping || phase==Phase.Make)) PlanMenu(m,time);
        if (selectMenu && phase!=Phase.Customer) return "WAIT";
        int target=activeFish;
        int stock=Fillets(m,target);
        if (phase==Phase.Customer)
        {
            int delta=targetPlate-m.BoxManager.CursorPosIdx;
            if (delta!=0) return delta>0 ? "RIGHT":"LEFT";
            selectMenu=true;
            return "Z";
        }
        if (phase==Phase.ToppingCase)
        {
            if (stock>0 && !prepping) return "DOWN";
            int delta=target-m.Topping.CursorPosIdx;
            if (delta==0 && target>=3 && StageForRice(m)) return "WAIT";
            return delta==0 ? "Z":(delta>0 ? "RIGHT":"LEFT");
        }
        if (phase==Phase.CuttingBoard)
        {
            var raw=m.CuttingBoard.ToppingBlock;
            bool cut=false;
            int freeSlots=KitchenLink.ReadFillets(m).Count(piece=>piece==null);
            bool beforeFirst=trimDecisions && target<2 && 10-freeSlots==visitStart;
            if (beforeFirst && (raw==null || (int)raw.YakitoriType!=target || KitchenLink.BoardInputBusy(m)))
            {
                // The parent repeats confirm on alternate frames until input is
                // accepted. Advance that edge clock without submitting an early cut.
                if (preserveBoardTaps && raw!=null && (int)raw.YakitoriType==target && freeSlots>0 && raw.CheckStockNum()>0)
                    PressEdge("Z");
                return "WAIT";
            }
            if (!HasNetwork)
            {
                int targetCount=prepTarget;
                if (!(prepping && forecast!=0) && m.Ohitsu.IsMakingItSumeshi && needed[target]>stock) targetCount+=Math.Max(0,(int)stockWeights[2]);
                if (!(prepping && forecast!=0) && (ricePlan==0 || !m.Ohitsu.CheckStock() || KitchenLink.RiceCount(m)>4) && stockWeights.Length>3 && stockWeights[3]>0 && raw!=null && raw.CheckStockNum()==1 &&
                    time>8 && stock>0 && stock<8) targetCount=Math.Max(stock+1,targetCount);
                cut=raw!=null && (int)raw.YakitoriType==target && stock<targetCount &&
                    raw.CheckStockNum()>0 && !m.FilletDish.CheckNoneSpace();
                if (sliceCost>0 && !prepping && m.Ohitsu.CheckStock() && raw!=null && (int)raw.YakitoriType==target)
                    cut=raw.CheckStockNum()>0 && freeSlots>0 && AnotherSlice(m,target,stock,freeSlots,time);
                if (freeSlots<=reserveSlots && (stock>0 || prepping) &&
                    !(sliceCost>0 && !prepping && liveNeeded[target]>stock && freeSlots>0)) cut=false;
                if (prepping && !shortagePrep && !m.Ohitsu.IsMakingItSumeshi && stock>0) cut=false;
            }
            if ((HasNetwork || collectStrategy || eventDataset) && raw!=null && (int)raw.YakitoriType==target)
                cut=StrategicBoard(m,time,target,stock,freeSlots,raw.CheckStockNum(),cut);
            if(cut && raw.CheckStockNum()==1) lastCutAttempts++;
            if (!cut && (prepping || beforeFirst)) {prepping=false;shortagePrep=false;justReturned=true;leavingBoard=true;}
            return cut ? "Z":"X";
        }
        if (phase==Phase.Topping)
        {
            if (stock<=0 || prepping)
            {
                if (!quickReturn) return "UP";
                shortcutPending=true;
                shortcutFrom=m.FilletDish.CursorPosIdx;
                return "X";
            }
            int index=m.FilletDish.CheckFilletIdx((Fish)target);
            var cur=m.FilletDish.GetSeleToppingObj(false);
            if (cur!=null && (int)cur.YakitoriType==target) return StageForRice(m) ? "WAIT" : "Z";
            int pos=m.FilletDish.CursorPosIdx;
            if (index/5!=pos/5) return index/5>pos/5 ? "RIGHT":"LEFT";
            return index>pos ? "DOWN":"UP";
        }
        if (phase==Phase.Make)
        {
            var raw=m.CuttingBoard.ToppingBlock;
            if (prepping || (raw!=null && (int)raw.YakitoriType!=target)) return "X";
        }
        return "Z";
    }
}
