using System;
using System.Collections.Generic;
using System.Linq;

public static partial class EngineAgent
{
    static readonly string inputSet=Environment.GetEnvironmentVariable("SUSHI_STRATEGY_INPUTS") ?? "basic";
    static readonly bool orderInputs=inputSet=="order" || inputSet=="both";
    static readonly bool stockInputs=inputSet=="stock" || inputSet=="both";
    static readonly Dictionary<int,double[]> conditionalTickets=new Dictionary<int,double[]>();
    static readonly HashSet<int> auditedSlots=new HashSet<int>();

    sealed partial class KitchenView
    {
        readonly double[][] probabilities=new double[5][];

        double[] AfterReplacing(int p)
        {
            var orders=Takoyaki_Define.OM.PlayerOrders[0].orders;
            var counts=new int[7];
            for (int i=0;i<orders.Length;i++)
            {
                if (i==p || !orders[i].IsEnableOrder || orders[i].Orderlist==null) continue;
                foreach (var item in orders[i].Orderlist) counts[(int)item.baseType]++;
            }
            int key=0;
            foreach (int count in counts) key=7*key+count;
            double[] probs;
            if (!conditionalTickets.TryGetValue(key,out probs))
            {
                var demand=new double[7,2];
                TicketProbabilities(0,1,counts,new int[7],demand);
                probs=new double[14];
                for (int f=0;f<7;f++) { probs[2*f]=demand[f,0]; probs[2*f+1]=demand[f,1]; }
                conditionalTickets[key]=probs;
            }
            if (collectStrategy && p>=0 && auditedSlots.Add(p))
                UnityEngine.Debug.Log("SUSHI replacement "+p+"|"+string.Join(",",counts)+"|"+
                    string.Join(",",probs.Select(v=>v.ToString("R",inv)).ToArray()));
            return probs;
        }

        double[] Probabilities(int p)
        {
            int index=p<0 ? 4:p;
            if (probabilities[index]!=null) return probabilities[index];
            if (p>=0) return probabilities[index]=AfterReplacing(p);
            // A prep or wait option has no destination. Give all currently open orders equal weight.
            var mean=new double[14];
            int active=0;
            for (int i=0;i<4;i++) if (next[i]>=0)
            {
                active++;
                var values=Probabilities(i);
                for (int k=0;k<mean.Length;k++) mean[k]+=values[k];
            }
            if (active==0) return probabilities[index]=AfterReplacing(-1);
            for (int k=0;k<mean.Length;k++) mean[k]/=active;
            return probabilities[index]=mean;
        }

        void ExtraInputs(double[] x,int f,int p)
        {
            int offset=38;
            if (orderInputs)
            {
                var probs=Probabilities(p);
                Array.Copy(probs,0,x,offset,probs.Length);
                if (f>=0) { x[offset+14]=probs[2*f]; x[offset+15]=probs[2*f+1]; }
                offset+=16;
            }
            if (!stockInputs) return;
            if (f>=0)
            {
                int pos=m.FilletDish.CursorPosIdx, distance=6;
                var tray=KitchenLink.ReadFillets(m);
                for (int i=0;i<tray.Length;i++) if(tray[i]!=null && (int)tray[i].YakitoriType==f)
                    distance=Math.Min(distance,Math.Abs(i/5-pos/5)+Math.Abs(i%5-pos%5));
                x[offset]=distance/6.0;
            }
            if (p<0) return;
            int total=0, stagedPieces=0, cuts=0, shortage=0;
            for (int k=0;k<7;k++)
            {
                int n=ticket[p,k];
                total+=n; stagedPieces+=Math.Min(n,ready[k]);
                if (k<3) cuts+=Math.Max(0,n-ready[k]);
                shortage+=Math.Max(0,n-ready[k]-raw[k]);
            }
            int sheets=ticket[p,3]+ticket[p,4];
            shortage=Math.Max(shortage,Math.Max(total-rice,sheets-nori));
            x[offset+1]=stagedPieces/3.0; x[offset+2]=cuts/3.0;
            x[offset+3]=sheets/3.0; x[offset+4]=shortage/3.0;
            x[offset+5]=shortage==0 ? 1:0;
        }
    }
}
