using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using UnityEngine;
using Machine = Takoyaki_TakoyakiMachine;

// Exchanges visible kitchen state and one controller action with a local researcher.
public static class KitchenLink
{
    static readonly string port = Environment.GetEnvironmentVariable("SUSHI_PORT");
    public static bool Enabled { get { return !string.IsNullOrEmpty(port); } }
    public static bool Holding { get; private set; }
    static TcpClient client;
    static StreamReader reader;
    static StreamWriter writer;
    static readonly Dictionary<string,FieldInfo> fields = new Dictionary<string,FieldInfo>();
    static T Field<T>(object obj, string name)
    {
        string key = obj.GetType().FullName+"."+name;
        FieldInfo f;
        if (!fields.TryGetValue(key,out f))
        {
            f = obj.GetType().GetField(name,BindingFlags.Public|BindingFlags.Instance|BindingFlags.NonPublic);
            fields.Add(key,f);
        }
        return (T)f.GetValue(obj);
    }
    public static Takoyaki_TakoyakiBall[] ReadFillets(Machine m) { return Field<Takoyaki_TakoyakiBall[]>(m.FilletDish,"toppingObjs"); }
    public static int RiceCount(Machine m) { return Math.Max(0,Field<Array>(m.Ohitsu,"shariObjList").Length-Field<int>(m.Ohitsu,"shariIdx")); }
    public static int NoriCount(Machine m) { return Math.Max(0,Field<Array>(m.NoriDish,"noriBase").Length-Field<int>(m.NoriDish,"shariIdx")); }
    public static bool[] Restocks(Machine m) { return Field<bool[]>(m.Topping,"isRestock"); }
    public static bool BoardInputBusy(Machine m)
    {
        return Field<bool>(m,"duringInteractMachine") || m.CuttingBoard.IsMovingObj ||
            m.CuttingBoard.IsMaking || m.Topping.IsRestocking;
    }
    public static bool SlabTrimmed(Machine m, int fish)
    {
        var slab = m.CuttingBoard.ToppingBlock;
        if (slab == null || (int)slab.YakitoriType != fish) slab = m.Topping.GetToppingBlock(fish);
        return slab != null && slab.CheckStockNum() > 0 && slab.IsRemoveOtherObj;
    }
    static readonly string[] keys={"WAIT","UP","RIGHT","LEFT","DOWN","Z","X","HOLD_Z"};

    static void Observe(Machine m,float time,Action<string,int> add)
    {
        add("time_ms",(int)Math.Round(time*1000));
        add("score",Takoyaki_Define.PM.GetAllUserRecordArray(true)[0]);
        add("phase",(int)m.CurrentProcessType);
        add("tray_cursor",m.Topping.CursorPosIdx);
        add("fillet_cursor",m.FilletDish.CursorPosIdx);
        add("plate_cursor",m.BoxManager.CursorPosIdx);
        add("busy",Field<bool>(m,"duringInteractMachine") ? 1:0);
        add("hold_z",Holding ? 1:0);
        var rice=m.Ohitsu;
        var nori=m.NoriDish;
        add("rice",RiceCount(m));
        add("rice_refill",rice.IsMakingItSumeshi ? 1:0);
        add("nori",NoriCount(m));
        add("nori_refill",nori.IsRestock ? 1:0);
        add("raw_refilling",m.Topping.IsRestocking ? 1:0);
        add("board_raw",m.CuttingBoard.ToppingBlock==null ? -1:(int)m.CuttingBoard.ToppingBlock.YakitoriType);
        add("board_raw_count",m.CuttingBoard.ToppingBlock==null ? 0:m.CuttingBoard.ToppingBlock.CheckStockNum());
        add("board_piece",m.CuttingBoard.Ball==null ? -1:(int)m.CuttingBoard.Ball.YakitoriType);
        add("board_moving",m.CuttingBoard.IsMovingObj ? 1:0);
        add("board_making",m.CuttingBoard.IsMaking ? 1:0);
        var restocks=Restocks(m);
        for (int f=0;f<7;f++)
        {
            var block=m.Topping.GetToppingBlock(f);
            add("raw_"+f,block==null ? 0:block.CheckStockNum());
            add("raw_refill_"+f,restocks[f] ? 1:0);
        }
        var fillets=Field<Takoyaki_TakoyakiBall[]>(m.FilletDish,"toppingObjs");
        for (int i=0;i<fillets.Length;i++) add("fillet_"+i,fillets[i]==null ? -1:(int)fillets[i].YakitoriType);
        var boxes=m.BoxManager.Boxes;
        var orders=Takoyaki_Define.OM.PlayerOrders[0].orders;
        for (int i=0;i<boxes.Length;i++)
        {
            bool visible=orders[i].IsEnableOrder && orders[i].Orderlist!=null;
            var served=Field<List<Takoyaki_TakoyakiBall>>(boxes[i],"putOnTakoBallList");
            add("open_"+i,visible ? 1:0);
            for (int j=0;j<3;j++)
            {
                var item=visible && j<orders[i].Orderlist.Length ? orders[i].Orderlist[j] : null;
                var onBoard=served!=null && j<served.Count ? served[j] : null;
                add("want_"+i+"_"+j,item==null ? -1:(int)item.baseType);
                add("style_"+i+"_"+j,item==null ? -1:(int)item.toppingType);
                add("served_"+i+"_"+j,onBoard==null ? -1:(int)onBoard.YakitoriType);
                add("served_style_"+i+"_"+j,onBoard==null ? -1:(int)onBoard.ToppingType);
            }
        }
    }

    public static string Observation(Machine m,float time)
    {
        var values=new List<int>(94);
        Observe(m,time,(key,value)=>values.Add(value));
        return string.Join(",",values);
    }
    public static void AuditFrame(Machine m,float time,string action)
    {
        Debug.Log("SUSHI parity "+action+"|"+Observation(m,time));
    }

    public static void Decide(Machine m, float time, string guide)
    {
        var names=new List<string>();
        var data=new List<int>();
        Observe(m,time,(name,value)=>{ names.Add(name); data.Add(value); });
        try
        {
            if (client==null)
            {
                client=new TcpClient();
                client.NoDelay=true;
                client.Connect(IPAddress.Loopback,int.Parse(port,CultureInfo.InvariantCulture));
                client.ReceiveTimeout=15000;
                client.SendTimeout=15000;
                reader=new StreamReader(client.GetStream());
                writer=new StreamWriter(client.GetStream(),new UTF8Encoding(false)) { AutoFlush=true };
                writer.WriteLine(Environment.GetEnvironmentVariable("SUSHI_TOKEN"));
                writer.WriteLine(string.Join(",",names.ToArray()));
            }
            writer.WriteLine(Array.IndexOf(keys,guide)+"|"+string.Join(",",data.ConvertAll(x=>x.ToString(CultureInfo.InvariantCulture)).ToArray()));
            int action=int.Parse(reader.ReadLine(),CultureInfo.InvariantCulture);
            if (action<0 || action>=keys.Length) throw new InvalidDataException("Invalid action");
            bool wasHolding=Holding;
            Holding=action==7;
            if (action>=1 && action<=4 && EngineAgent.PressEdge(keys[action])) m.MoveCursor((Machine.MoveCursorDirection)(action-1));
            else if ((action==5 || action==6) && !(wasHolding && action==5) && EngineAgent.PressEdge(keys[action])) m.ControlProcessAdvance(false,action==6);
            else if (Holding) m.ControlProcessAdvance(wasHolding,false);
        }
        catch (Exception e)
        {
            Holding=false;
            UnityEngine.Debug.LogError("SUSHI controller stopped: "+e.Message);
            Application.Quit();
        }
    }
    public static void Finish(int score)
    {
        if (writer==null) return;
        writer.WriteLine("END|"+score);
        client.Close();
    }
}
