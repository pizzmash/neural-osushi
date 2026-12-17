using System;
using System.Globalization;
using System.Linq;
using Machine = Takoyaki_TakoyakiMachine;

// An option selects a plate when a finished piece is ready. Cooking remains a fixed low-level policy.
public static partial class EngineAgent
{
    static int plate = -1;
    static readonly string strategy = Environment.GetEnvironmentVariable("SUSHI_POLICY") ?? "fixed";
    static readonly bool explore = Environment.GetEnvironmentVariable("SUSHI_EXPLORE") == "1";
    static readonly Random policyRandom = new Random(ReadInt("SUSHI_POLICY_SEED", 12345));
    static readonly double[] weights = (Environment.GetEnvironmentVariable("SUSHI_WEIGHTS") ?? "0,0,0,0,0,0")
        .Split(',').Select(v => double.Parse(v, CultureInfo.InvariantCulture)).ToArray();
    static string Number(double n) { return n.ToString("R", CultureInfo.InvariantCulture); }

    static int ChoosePlate(Machine machine, float remaining)
    {
        int current = machine.BoxManager.CursorPosIdx;
        if (strategy == "fixed") return current;
        var orders = Takoyaki_Define.OM.PlayerOrders[0].orders;
        var boxes = machine.BoxManager.Boxes;
        var features = new double[boxes.Length][];
        var logits = new double[boxes.Length];
        for (int i = 0; i < boxes.Length; i++)
        {
            var ticket = orders[i];
            int count = boxes[i].PutOnTakoCount;
            int wanted = ticket.IsEnableOrder && ticket.Orderlist != null ?
                ticket.Orderlist.Count(item => (int)item.baseType == fish) : 0;
            bool match = wanted > count;
            double distance = Math.Abs(i-current) / 3.0;
            features[i] = new double[] {match ? 1 : 0, Math.Max(0,wanted-count)/3.0, count/3.0,
                distance, match && count >= 2 ? 1 : 0, ticket.IsEnableOrder ? 1 : 0};
            if (strategy == "random") logits[i] = 0;
            else if (strategy == "rule") logits[i] = (match ? 2 : 0) + wanted*0.1 - distance*0.15 + count*0.02;
            else if (strategy == "learned") logits[i] = features[i].Zip(weights, (x,w) => x*w).Sum();
            else throw new ArgumentException("Unknown plate policy " + strategy);
        }
        return Draw(remaining,features,logits,strategy);
    }

    static int Draw(float remaining, double[][] features, double[] logits, string kind)
    {
        double largest = logits.Max();
        int chosen = Array.IndexOf(logits,largest);
        if (explore || kind == "random")
        {
            double[] mass = logits.Select(x => Math.Exp(x-largest)).ToArray();
            double draw = policyRandom.NextDouble()*mass.Sum();
            chosen = 0;
            while (chosen+1 < mass.Length && (draw -= mass[chosen]) >= 0) chosen++;
        }
        int score = Takoyaki_Define.PM.GetAllUserRecordArray(true)[0];
        UnityEngine.Debug.Log("SUSHI choice " + Number(remaining) + "|" + score + "|" + chosen + "|" +
            string.Join(";", features.Select(f => string.Join(",", f.Select(Number).ToArray())).ToArray()));
        return chosen;
    }

    static bool completing, hasRecipe;
    static int targetPlate;
    static readonly System.Reflection.FieldInfo servedField = typeof(Takoyaki_TakoBox).GetField("putOnTakoBallList",
        System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);

    static void UpdateRecipe(Machine m, float remaining)
    {
        if (m.CurrentProcessType == Machine.TakoyakiProcessType.Customer) { completing = true; return; }
        if (m.CurrentProcessType != Machine.TakoyakiProcessType.ToppingCase &&
            m.CurrentProcessType != Machine.TakoyakiProcessType.Topping) return;
        if (hasRecipe && !completing) return;
        var boxes = m.BoxManager.Boxes;
        var orders = Takoyaki_Define.OM.PlayerOrders[0].orders;
        var features = new double[boxes.Length * 3][];
        var logits = new double[features.Length];
        string kind = strategy.Substring(6);
        for (int i=0;i<boxes.Length;i++)
        {
            var order = orders[i];
            // The served pieces on the four boards and their outstanding tickets are visible to the player.
            var missing = new System.Collections.Generic.List<Takoyaki_Order.OrderData>();
            if (order.IsEnableOrder && order.Orderlist != null) missing.AddRange(order.Orderlist);
            var served = (System.Collections.Generic.IEnumerable<Takoyaki_TakoyakiBall>)servedField.GetValue(boxes[i]);
            if (served != null)
            foreach (var piece in served)
            {
                if (piece == null) continue;
                int match = missing.FindIndex(x => x.CheckSame(piece));
                if (match >= 0) missing.RemoveAt(match);
            }
            int count = boxes[i].PutOnTakoCount;
            for (int f=0; f<3; f++)
            {
                int index = i*3+f;
                bool inStock = m.FilletDish.CheckHaveFillet((Takoyaki_Define.YakitoriType)f);
                int wanted = missing.Count(item => (int)item.baseType==f);
                double travel = (Math.Abs(i-m.BoxManager.CursorPosIdx) + (inStock ? 0 : Math.Abs(f-m.Topping.CursorPosIdx))) / 5.0;
                features[index] = new double[] {wanted>0 ? 1 : 0, wanted/3.0, count/3.0, travel,
                    wanted>0 && count==2 ? 1 : 0, inStock ? 1 : 0};
                if (kind=="random") logits[index] = 0;
                else if (kind=="rule") logits[index] = (wanted>0 ? 3 : 0) + count*0.2 - travel*0.3 + (inStock ? 0.3 : 0);
                else if (kind=="learned") logits[index] = features[index].Zip(weights,(x,w)=>x*w).Sum();
                else throw new ArgumentException("Unknown joint policy");
            }
        }
        int choice = Draw(remaining,features,logits,kind);
        activeFish = choice%3;
        targetPlate = choice/3;
        hasRecipe = true;
        completing = false;
    }
}
