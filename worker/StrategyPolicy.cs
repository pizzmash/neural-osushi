using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using Machine = Takoyaki_TakoyakiMachine;

// Action ids 0..27 serve a fish to a ticket, 28..30 prepare a fish, 31 waits,
// and 32/33 leave the board or cut once more. Absolute time and stock are observable.
public static partial class EngineAgent
{
    static readonly bool collectStrategy = Environment.GetEnvironmentVariable("SUSHI_STRATEGY_DATA") == "1";
    static readonly bool correctionLabels = Environment.GetEnvironmentVariable("SUSHI_STRATEGY_CORRECT") == "1";
    static bool askingTeacher;
    static readonly string networkFile = Environment.GetEnvironmentVariable("SUSHI_STRATEGY_MODEL");
    static readonly bool boardOnly = Environment.GetEnvironmentVariable("SUSHI_STRATEGY_HEADS") == "board";
    static bool NetworkMenu { get { return HasNetwork && !boardOnly; } }
    static bool HasNetwork { get { return !string.IsNullOrEmpty(networkFile); } }
    static float waitUntil = float.PositiveInfinity, lastWaitExample = float.PositiveInfinity;
    static double[][] network;
    static readonly bool eventDataset=Environment.GetEnvironmentVariable("SUSHI_EVENTS")=="1";
    static readonly bool uniformProbe = Environment.GetEnvironmentVariable("SUSHI_PROBE_UNIFORM") == "1";
    static readonly double rolloutTemperature=ReadInt("SUSHI_RL_TEMP",0)/100.0;
    static readonly System.Random rolloutRandom=new System.Random(ReadInt("SUSHI_SAMPLE_SEED",1));
    static int boardStock = -1, boardRaw = -1, boardRice = -1;
    static readonly bool trimDecisions = Environment.GetEnvironmentVariable("SUSHI_TRIM_DECISIONS")=="1";
    static readonly bool preserveBoardTaps = Environment.GetEnvironmentVariable("SUSHI_PRESERVE_BOARD_TAPS")=="1";
    static bool enteredFreshSlab;
    static bool boardAction;
    static readonly CultureInfo inv = CultureInfo.InvariantCulture;

    sealed partial class KitchenView
    {
        public Machine m;
        public float time;
        public int rice, nori, free;
        public int[] demand = new int[7], ready = new int[7], raw = new int[7], next = new int[4];
        public int[,] ticket = new int[4,7];
        public KitchenView(Machine machine, float seconds)
        {
            m=machine; time=seconds;
            rice=KitchenLink.RiceCount(m); nori=KitchenLink.NoriCount(m);
            ReadTicketDemand(m,demand,next,null,ticket);
            foreach (var piece in KitchenLink.ReadFillets(m))
                if (piece==null) free++; else ready[(int)piece.YakitoriType]++;
            for (int f=0;f<7;f++)
            {
                var block=m.Topping.GetToppingBlock(f);
                raw[f]=block==null ? 0 : block.CheckStockNum();
            }
            var board=m.CuttingBoard.ToppingBlock;
            if (board!=null) raw[(int)board.YakitoriType]=Math.Max(raw[(int)board.YakitoriType],board.CheckStockNum());
        }
        public double[] Features(int id, int f, int p)
        {
            var x=new double[38+(orderInputs ? 16:0)+(stockInputs ? 6:0)];
            if (id==32) return x; // Reference logit for leaving the board.
            x[0]=1; x[1]=id<28 ? 1:0; x[2]=id>=28 && id<31 ? 1:0;
            x[3]=id==31 ? 1:0; x[4]=id==33 ? 1:0;
            if (f>=0) x[5+f]=1;
            x[12]=time/180; x[13]=Math.Min(time,20)/20; x[14]=rice/14.0;
            x[15]=rice==0 ? 1:0;
            x[16]=rice==0 ? Math.Max(0,Math.Min(1,(riceEmptyAt-time)/8.0)):0;
            x[17]=nori/8.0; x[18]=free/10.0; x[19]=demand.Sum()/12.0;
            if (f>=0)
            {
                x[20]=ready[f]/5.0; x[21]=ready[f]>0 ? 1:0; x[22]=raw[f]/10.0;
                x[23]=raw[f]==1 ? 1:0; x[24]=demand[f]/5.0;
                x[25]=(demand[f]-ready[f])/5.0;
                var block=m.CuttingBoard.ToppingBlock;
                x[26]=block!=null && (int)block.YakitoriType==f ? 1:0;
                x[27]=Math.Abs(m.Topping.CursorPosIdx-f)/6.0;
                x[28]=(f==3 || f==4) && nori==0 ? 1:0; x[29]=f>=3 ? 1:0;
            }
            if (p>=0)
            {
                x[30]=m.BoxManager.Boxes[p].PutOnTakoCount/3.0; x[31]=ticket[p,f]/3.0;
                x[32]=next[p]==f ? 1:0; x[33]=Math.Abs(m.BoxManager.CursorPosIdx-p)/3.0;
                x[34]=p/3.0;
            }
            if (id==33)
            {
                x[35]=prepping ? 1:0; x[36]=(10-free-visitStart)/5.0;
            }
            x[37]=demand.Where((v,i)=>v>0 && (ready[i]>0 || (raw[i]>0 && (i>=3 || free>0))) && !((i==3||i==4)&&nori==0)).Sum()/12.0;
            if (orderInputs || stockInputs) ExtraInputs(x,f,p);
            return x;
        }
    }

    static double NetworkScore(double[] x)
    {
        if (network==null)
        {
            network=File.ReadAllLines(networkFile).Select(s=>s.Split(',').Select(t=>double.Parse(t,inv)).ToArray()).ToArray();
            if (network.Length!=x.Length+1 || network.Any(row=>row.Length!=network[0].Length))
                throw new InvalidDataException("Incompatible strategy network");
        }
        double score=0;
        for (int j=0;j<network[0].Length;j++)
        {
            double h=0;
            for (int k=0;k<x.Length;k++) h+=network[k][j]*x[k];
            score+=Math.Tanh(h)*network[x.Length][j];
        }
        return score;
    }

    static void RecordProbeTail()
    {
        if (!eventDataset || rolloutTemperature <= 0) return;
        // Extra policy draws for an independent simulation with more decision points.
        var draws = Enumerable.Range(0,64).Select(i=>rolloutRandom.NextDouble().ToString("R",inv));
        UnityEngine.Debug.Log("SUSHI action-tail "+string.Join(",",draws.ToArray()));
    }

    static readonly int tokenPort=ReadInt("SUSHI_TOKEN_PORT",0);
    static System.Net.Sockets.TcpClient tokenClient;
    static StreamReader tokenReader;
    static StreamWriter tokenWriter;

    // Optional fast-player counterfactual: account for a single live inference request at 60 Hz.
    static readonly bool chargeLatency=Environment.GetEnvironmentVariable("SUSHI_CHARGE_LATENCY")=="1";
    static int chargeFrames,releaseInputAt;
    static string delayedInput;
    static int TokenDecision(float time,List<int> ids,List<double[]> rows)
    {
        if (tokenClient==null)
        {
            tokenClient=new System.Net.Sockets.TcpClient();
            tokenClient.NoDelay=true;
            tokenClient.ReceiveTimeout=15000;
            tokenClient.SendTimeout=15000;
            tokenClient.Connect(System.Net.IPAddress.Loopback,tokenPort);
            tokenReader=new StreamReader(tokenClient.GetStream());
            tokenWriter=new StreamWriter(tokenClient.GetStream(),new System.Text.UTF8Encoding(false)) { AutoFlush=true };
            tokenWriter.WriteLine(Environment.GetEnvironmentVariable("SUSHI_POLICY_SECRET"));
        }
        var kitchen=Takoyaki_Define.PM.Players[0].Machine;
        int board=ids[0]==32 ? activeFish : -1;
        int target=board>=0 && !prepping ? targetPlate : -1;
        string matrix=string.Join(",",rows.SelectMany(x=>x).Select(v=>v.ToString("G9",inv)).ToArray());
        string obs=KitchenLink.Observation(kitchen,time);
        if (trimDecisions)
        {
            int cuts=board<0 ? 0 : KitchenLink.ReadFillets(kitchen).Count(piece=>piece!=null)-visitStart;
            obs+=","+(KitchenLink.SlabTrimmed(kitchen,0)?1:0)+","+(KitchenLink.SlabTrimmed(kitchen,1)?1:0)+","+cuts+","+(board>=0 && enteredFreshSlab ? 1:0);
        }
        tokenWriter.WriteLine(board+"|"+target+"|"+obs+"|"+string.Join(",",ids)+"|"+matrix);
        string[] response=tokenReader.ReadLine().Split('|');
        int action=int.Parse(response[0],inv);
        if (chargeLatency)
            chargeFrames=Math.Max(0,(int)Math.Ceiling(double.Parse(response[1],inv)*.06)-1);
        if (!ids.Contains(action)) throw new InvalidDataException("Policy returned unavailable action");
        return action;
    }

    static int DecideStrategy(float time, List<int> ids, List<double[]> rows, int label)
    {
        int selected=label;
        if (tokenPort>0)
        {
            try { selected=TokenDecision(time,ids,rows); }
            catch (Exception error)
            {
                UnityEngine.Debug.LogError("SUSHI token inference stopped "+error.Message);
                UnityEngine.Application.Quit();
                throw;
            }
        }
        else if (HasNetwork && (!boardOnly || ids[0]==32))
        {
            int best=0;
            var logits=new double[ids.Count];
            for (int k=0;k<ids.Count;k++)
            {
                logits[k]=NetworkScore(rows[k]);
                if (logits[k]>logits[best]) best=k;
            }
            if (rolloutTemperature>0)
            {
                double max=logits[best];
                for (int k=0;k<logits.Length;k++) logits[k]=uniformProbe ? 1.0 : Math.Exp((logits[k]-max)/rolloutTemperature);
                double quantile=rolloutRandom.NextDouble();
                double sum=logits.Sum(), draw=quantile*sum;
                if (eventDataset) UnityEngine.Debug.Log("SUSHI action-draw "+quantile.ToString("R",inv));
                best=0;
                while (best+1<ids.Count && draw>=logits[best]) { draw-=logits[best]; best++; }
                int score=Takoyaki_Define.PM.GetAllUserRecordArray(true)[0];
                string matrix=string.Join(";",rows.Select(row=>string.Join(",",row.Select(v=>v.ToString("G8",inv)).ToArray())).ToArray());
                UnityEngine.Debug.Log("SUSHI rl "+Number(time)+"|"+score+"|"+ids[best]+"|"+best+"|"+
                    (logits[best]/sum).ToString("R",inv)+"|"+matrix);
            }
            selected=ids[best];
        }
        if (eventDataset)
        {
            var kitchen=Takoyaki_Define.PM.Players[0].Machine;
            string matrix=string.Join(";",rows.Select(row=>string.Join(",",row.Select(v=>v.ToString("G8",inv)).ToArray())).ToArray());
            ProbeMark("decision",selected);
            UnityEngine.Debug.Log("SUSHI event "+selected+"|"+string.Join(",",ids)+"|"+KitchenLink.Observation(kitchen,time)+"|"+matrix);
        }
        if (collectStrategy)
        {
            var payload=ids.Select((id,k)=>id+":"+string.Join(",",rows[k].Select(v=>v.ToString("G7",inv)).ToArray()));
            bool correction=correctionLabels && ids[0]!=32;
            string prefix=correction ? "SUSHI correction " : "SUSHI strategy ";
            UnityEngine.Debug.Log(prefix+Number(time)+"|"+(correction ? label:selected)+"|"+string.Join(";",payload.ToArray()));
        }
        return selected;
    }

    // Query the unchanged teacher on a learner-visited state without changing the learner's intent.
    // PlanMenu reads the kitchen and writes only these planning fields.
    static int TeacherLabel(Machine m,float time)
    {
        var previousNeeded=needed;
        var previousForecast=nextDemand;
        var previousTargets=(int[])forecastTargets.Clone();
        int fishBefore=activeFish, plateBefore=targetPlate, targetBefore=prepTarget;
        bool prepBefore=prepping, shortageBefore=shortagePrep, returnedBefore=justReturned, selectBefore=selectMenu;
        askingTeacher=true;
        try
        {
            needed=new int[7];
            PlanMenu(m,time);
            return selectMenu ? 31 : prepping ? 28+activeFish : 4*activeFish+targetPlate;
        }
        finally
        {
            askingTeacher=false; needed=previousNeeded; nextDemand=previousForecast;
            previousTargets.CopyTo(forecastTargets,0);
            activeFish=fishBefore; targetPlate=plateBefore; prepTarget=targetBefore;
            prepping=prepBefore; shortagePrep=shortageBefore; justReturned=returnedBefore; selectMenu=selectBefore;
        }
    }

    static void StrategicMenu(Machine m,float time,int teacher)
    {
        if (!NetworkMenu && teacher==31 && lastWaitExample-time<.25f) return;
        if (teacher==31) lastWaitExample=time;
        var s=new KitchenView(m,time);
        var ids=new List<int>(); var rows=new List<double[]>();
        for (int f=0;f<7;f++)
        {
            if (s.ready[f]==0 && (s.raw[f]==0 || (f<3 && s.free==0))) continue;
            for (int p=0;p<4;p++) if (s.ticket[p,f]>0)
            {
                int id=f*4+p; ids.Add(id); rows.Add(s.Features(id,f,p));
            }
        }
        for (int f=0;f<3;f++) if (s.raw[f]>0 && s.free>0)
        {
            ids.Add(28+f); rows.Add(s.Features(28+f,f,-1));
        }
        ids.Add(31); rows.Add(s.Features(31,-1,-1));
        int selected=DecideStrategy(time,ids,rows,teacher);
        if (!NetworkMenu) return;
        prepping=selected>=28 && selected<31;
        shortagePrep=false;
        justReturned=false;
        selectMenu=selected==31;
        if (selectMenu) { waitUntil=time-.25f; return; }
        if (prepping) { activeFish=selected-28; targetPlate=-1; }
        else { activeFish=selected/4; targetPlate=selected%4; }
        if (trimDecisions)
            enteredFreshSlab=activeFish<2 && !KitchenLink.SlabTrimmed(m,activeFish);
    }

    static bool StrategicBoard(Machine m,float time,int target,int stock,int free,int raw,bool teacher)
    {
        if (raw<=0 || free<=0) return false;
        // A chosen prep option has to create one slice; a serve requires at least one.
        if ((!trimDecisions || target>=2) && ((prepping && 10-free==visitStart) || (!prepping && stock==0))) return HasNetwork || teacher;
        int rice=KitchenLink.RiceCount(m);
        if (stock!=boardStock || raw!=boardRaw || rice!=boardRice)
        {
            boardStock=stock; boardRaw=raw; boardRice=rice;
            var view=new KitchenView(m,time);
            var ids=new List<int>{32,33};
            var rows=new List<double[]>{view.Features(32,target,-1),view.Features(33,target,prepping ? -1:targetPlate)};
            boardAction=DecideStrategy(time,ids,rows,teacher ? 33:32)==33;
            if (eventDataset && trimDecisions && target<2 && 10-free==visitStart)
                UnityEngine.Debug.Log("SUSHI first-cut "+target+"|"+enteredFreshSlab+"|"+
                    KitchenLink.SlabTrimmed(m,target)+"|"+(boardAction?33:32));
        }
        return HasNetwork ? boardAction : teacher;
    }
}
