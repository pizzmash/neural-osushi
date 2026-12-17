using System;
using System.Reflection;
using System.Linq;
using System.Globalization;
using UnityEngine;
using Machine = Takoyaki_TakoyakiMachine;
using Fish = Takoyaki_Define.YakitoriType;

// Runs inside a separate research copy of the purchased Unity player.
public static partial class EngineAgent
{
    static int selectFrames, titleFrames, gameFrames;
    static readonly bool frameProbe = Environment.GetEnvironmentVariable("SUSHI_FRAME_PROBE") == "1";
    static int probeOrigin = -1, probeSequence;
    static readonly bool motorProbe = Environment.GetEnvironmentVariable("SUSHI_MOTOR_PROBE") == "1";
    static readonly bool sceneProbe = Environment.GetEnvironmentVariable("SUSHI_SCENE_CLOCK") == "1";
    static readonly bool rngProbe = Environment.GetEnvironmentVariable("SUSHI_RNG_PROBE") == "1";
    static UnityEngine.Random.State previousRng;
    static int rngOrigin = -1;

    // Read-only parity probe. Never call Range or send the stream to the policy.
    static void RecordRandomState(int frame)
    {
        var state = UnityEngine.Random.state;
        if (frame != 0 && state.Equals(previousRng)) return;
        previousRng = state;
        string[] words = new string[4];
        for (int i = 0; i < words.Length; i++)
        {
            var field = typeof(UnityEngine.Random.State).GetField("s" + i,
                BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance);
            uint word = unchecked((uint)Convert.ToInt64(field.GetValue(state)));
            words[i] = word.ToString(CultureInfo.InvariantCulture);
        }
        Debug.Log("SUSHI rng " + frame + "|" + string.Join(",", words));
    }
    static readonly int startupPad = ReadInt("SUSHI_STARTUP_PAD", 0);
    static Machine observedMachine;
    static int motorState = -1;
    static void MotorMark(string edge)
    {
        if (observedMachine == null) return;
        var m = observedMachine;
        int state = (int)m.CurrentProcessType | (m.Topping.IsRestocking ? 16 : 0)
                    | (m.CuttingBoard.IsMovingObj ? 32 : 0) | (m.CuttingBoard.IsMaking ? 64 : 0);
        if (state == motorState) return;
        motorState = state;
        Debug.Log("SUSHI motor "+gameFrames+"|"+Time.frameCount+"|"+edge+"|"+state+"|"+
            Time.time.ToString("R",CultureInfo.InvariantCulture)+"|"+
            Time.fixedTime.ToString("R",CultureInfo.InvariantCulture));
    }
    static readonly int releaseFrame = ReadInt("SUSHI_RELEASE_FRAME", 0);
    static bool heldBoundary, releasedBoundary;
    static int probeMask = -1, probeScore = -1;
    public sealed class LateProbe : MonoBehaviour
    {
        void LateUpdate()
        {
            if (!finished && Takoyaki_Define.GM.IsDuringGame())
            {
                ProbeState("late");
                if (motorProbe) MotorMark("late");
            }
        }
    }
    static void ProbeMark(string name, int value)
    {
        if (!frameProbe || probeOrigin < 0) return;
        Debug.Log("SUSHI tick "+(Time.frameCount-probeOrigin+1)+"|"+(probeSequence++)+"|"+
            name+"|"+value+"|"+Takoyaki_Define.GM.CurrentGameTime.ToString("R",CultureInfo.InvariantCulture));
    }
    static void ProbeState(string edge)
    {
        if (!frameProbe || probeOrigin < 0) return;
        var tickets = Takoyaki_Define.OM.PlayerOrders[0].orders;
        int mask = 0;
        for (int p=0; p<tickets.Length; p++)
            if (tickets[p].IsEnableOrder && tickets[p].Orderlist!=null) mask |= 1<<p;
        int score = Takoyaki_Define.PM.GetAllUserRecordArray(true)[0];
        if (mask != probeMask) { ProbeMark(edge+"_orders",mask); probeMask=mask; }
        if (score != probeScore) { ProbeMark(edge+"_score",score); probeScore=score; }
    }
    static readonly bool profiling=Environment.GetEnvironmentVariable("SUSHI_PROFILE")=="1";
    static readonly bool lean=Environment.GetEnvironmentVariable("SUSHI_LEAN")=="1";
    static readonly bool fastStartup=Environment.GetEnvironmentVariable("SUSHI_FAST_START")=="1";
    static long lastPlayTick;
    static double qpcOffset;
    [System.Runtime.InteropServices.DllImport("kernel32.dll")] static extern bool QueryPerformanceCounter(out long value);
    [System.Runtime.InteropServices.DllImport("kernel32.dll")] static extern bool QueryPerformanceFrequency(out long value);
    static void MarkTime(string name,long tick=0)
    {
        if (!profiling) return;
        if (tick==0) tick=System.Diagnostics.Stopwatch.GetTimestamp();
        double seconds=(double)tick/System.Diagnostics.Stopwatch.Frequency;
        if (name=="managed")
        {
            long counter,frequency;
            if (!QueryPerformanceCounter(out counter) || !QueryPerformanceFrequency(out frequency))
                throw new InvalidOperationException("Performance counter unavailable");
            qpcOffset=(double)counter/frequency-seconds;
        }
        UnityEngine.Debug.Log("SUSHI timing "+name+"|"+(qpcOffset+seconds).ToString("R",CultureInfo.InvariantCulture));
    }
    static bool started, finished;
    static float nextAction = float.PositiveInfinity;
    static readonly int seed = ReadInt("SUSHI_SEED", 1);
    static readonly bool paired = Environment.GetEnvironmentVariable("SUSHI_CLOCK") == "paired";
    static readonly float period = ReadInt("SUSHI_PERIOD_MS", 600) / 1000f;
    static readonly bool trace = Environment.GetEnvironmentVariable("SUSHI_TRACE") == "1";
    static int activeFish;
    static readonly int fish = ReadInt("SUSHI_FISH", 0);
    static int ReadInt(string name, int fallback)
    {
        int value;
        return int.TryParse(Environment.GetEnvironmentVariable(name), out value) ? value : fallback;
    }
    static readonly bool mute = Environment.GetEnvironmentVariable("SUSHI_MUTE") == "1";
    public static void ConfigureAudio()
    {
        MarkTime("managed");
        if (!mute) return;
        AudioListener.volume = 0f;
        VerifyMute("startup");
    }

    static void VerifyMute(string phase)
    {
        if (!mute) return;
        if (AudioListener.volume != 0f)
            throw new InvalidOperationException("Research player is not muted at " + phase);
        Debug.Log("SUSHI muted " + phase);
    }

    public static void Title(Scene_Title title)
    {
        if (++titleFrames == 1)
        {
            MarkTime("title");
            VerifyMute("title");
            Application.runInBackground = true;
            if (paired || Application.isBatchMode) Time.captureFramerate = 60;
            if (Application.isBatchMode)
            {
                QualitySettings.vSyncCount = 0;
                Application.targetFrameRate = -1;

            }
            UnityEngine.Debug.Log("SUSHI title");
        }
        if (titleFrames % 60 == 0) title.ClickModeSelectBtn();
    }
    public static void Select()
    {
        if (selectFrames==0 && !started) MarkTime("select");
        if (started || ++selectFrames < 150 + startupPad) return;
        var modes = Resources.FindObjectsOfTypeAll<GS_ModeSelect>();
        foreach (var mode in modes)
        {
            if (!mode.gameObject.scene.IsValid()) continue;
            started = true;
            SaveDataManager.Instance.SaveData.isFirstPlayHelp = true;
            var setting = GameSettingManager.Instance;
            setting.PlayerNum = 1;
            typeof(GS_ModeSelect).GetField("playerGroupList", BindingFlags.NonPublic | BindingFlags.Instance)
                .SetValue(mode, setting.PlayerGroupList);
            UnityEngine.Random.InitState(seed);
            if (fastStartup && Application.isBatchMode) Application.targetFrameRate=4000;
            MarkTime("load");
            UnityEngine.Debug.Log("SUSHI start seed=" + seed);
            typeof(GS_ModeSelect).GetMethod("StartPlayGame", BindingFlags.NonPublic | BindingFlags.Instance)
                .Invoke(mode, new object[] { GS_Define.PlayMode.SCORE_ATTACK });
            break;
        }
    }
    public static void InitialState()
    {
        UnityEngine.Random.InitState(seed);
        if (rngProbe) RecordRandomState(0);
    }
    public static void Control(Takoyaki_Player player)
    {
        if (Application.isBatchMode && Application.targetFrameRate != 4000) Application.targetFrameRate = 4000;
        if (!Application.isBatchMode && Input.GetKey(KeyCode.F8)) { Application.Quit(); return; }
        if (!Takoyaki_Define.GM.IsDuringGame()) return;
        if (rngProbe)
        {
            if (rngOrigin < 0) rngOrigin = Time.frameCount;
            RecordRandomState(Time.frameCount - rngOrigin + 1);
        }
        // Scene load duration varies independently of the order seed. Save the
        // first clock tick for fixed-rate replays without enabling a per-frame probe.
        if (gameFrames == 0 && (paired || Application.isBatchMode))
            Debug.Log("SUSHI scene-start " + Mathf.RoundToInt(Time.timeSinceLevelLoad * 60f));
        if (sceneProbe) Debug.Log("SUSHI scene "+Time.timeSinceLevelLoad.ToString("R",CultureInfo.InvariantCulture));
        if (motorProbe)
        {
            if (observedMachine == null)
            {
                observedMachine = player.Machine;
                if (!frameProbe) player.gameObject.AddComponent<LateProbe>();
            }
            MotorMark("input");
        }
        if (frameProbe)
        {
            if (probeOrigin < 0)
            {
                probeOrigin = Time.frameCount;
                player.gameObject.AddComponent<LateProbe>();
                ProbeMark("origin",probeOrigin);
            }
            ProbeState("before");
            if (Takoyaki_Define.GM.CurrentGameTime < .1f) ProbeMark("last_input",gameFrames);
        }
        if (profiling)
        {
            lastPlayTick=System.Diagnostics.Stopwatch.GetTimestamp();
            if (gameFrames==0) MarkTime("play",lastPlayTick);
        }
        float remaining = Takoyaki_Define.GM.CurrentGameTime;
        if (remaining > nextAction)
        {
            if (KitchenLink.Holding) player.Machine.ControlProcessAdvance(true,false);
            return;
        }
        nextAction = remaining - period;
        var m = player.Machine;
        if (lean && NetworkMenu && !trace && !KitchenLink.Enabled)
        {
            if (chargeLatency && delayedInput!=null)
            {
                if (Time.frameCount>=releaseInputAt)
                {
                    ApplyInput(m,delayedInput);
                    delayedInput=null;
                }
                gameFrames++;
                return;
            }
            string input=MenuAction(m,remaining);
            if (chargeLatency && chargeFrames>0)
            {
                releaseInputAt=Time.frameCount+chargeFrames;
                delayedInput=input;
                chargeFrames=0;
            }
            else ApplyInput(m,input);
            if (motorProbe) MotorMark("after");
            if (frameProbe) ProbeState("after");
            gameFrames++;
            return;
        }
        var phase = m.CurrentProcessType;
        bool joint = strategy.StartsWith("joint_", StringComparison.Ordinal);
        int targetFish = fish;
        if (joint)
        {
            UpdateRecipe(m, remaining);
            targetFish = activeFish;
        }
        bool stocked = m.FilletDish.CheckHaveFillet((Fish)targetFish);
        var action = "Z";
        if (phase == Machine.TakoyakiProcessType.ToppingCase)
        {
            int delta = targetFish - m.Topping.CursorPosIdx;
            if (stocked) action = "DOWN";
            else if (delta != 0) action = delta > 0 ? "RIGHT" : "LEFT";
        }
        if (phase == Machine.TakoyakiProcessType.CuttingBoard && stocked) action = "X";
        if (phase == Machine.TakoyakiProcessType.Topping && !stocked) action = "UP";
        if (joint && phase == Machine.TakoyakiProcessType.Topping && stocked)
        {
            int index = m.FilletDish.CheckFilletIdx((Fish)targetFish);
            var selected = m.FilletDish.GetSeleToppingObj(false);
            if (index >= 0 && (selected == null || (int)selected.YakitoriType != targetFish))
            {
                int pos = m.FilletDish.CursorPosIdx;
                if (index / 5 != pos / 5) action = index / 5 > pos / 5 ? "RIGHT" : "LEFT";
                else action = index > pos ? "DOWN" : "UP";
            }
        }
        if (phase == Machine.TakoyakiProcessType.Customer)
        {
            if (joint) plate = targetPlate;
            else if (strategy != "menu" && plate < 0) plate = ChoosePlate(m, remaining);
            int move = plate - m.BoxManager.CursorPosIdx;
            action = move == 0 ? "Z" : (move > 0 ? "RIGHT" : "LEFT");
        }
        else plate = -1;
        if (strategy == "menu") { action = MenuAction(m,remaining); waitedBlocked=blockedNow && action=="WAIT"; stocked=m.FilletDish.CheckHaveFillet((Fish)activeFish); }
        if (trace)
        {
            var orders = Takoyaki_Define.OM.PlayerOrders[0].orders;
            string visible = string.Join("/", orders.Select(o => !o.IsEnableOrder || o.Orderlist == null ? "-" :
                string.Join(".", o.Orderlist.Select(item => ((int)item.baseType).ToString()).ToArray())).ToArray());
            int scoreBefore = Takoyaki_Define.PM.GetAllUserRecordArray(true)[0];
            UnityEngine.Debug.Log("SUSHI trace " + string.Join(",", new string[] {
                gameFrames.ToString(), remaining.ToString("F3",CultureInfo.InvariantCulture), phase.ToString(),
                m.Topping.CursorPosIdx.ToString(), m.FilletDish.CursorPosIdx.ToString(), stocked.ToString(),
                visible, scoreBefore.ToString(), action }));
        }
        if (KitchenLink.Enabled)
            KitchenLink.Decide(m, remaining, action);
        else ApplyInput(m,action);
        if (motorProbe) MotorMark("after");
        if (frameProbe) ProbeState("after");
        if (++gameFrames % 100 == 1)
            UnityEngine.Debug.Log("SUSHI action=" + action + " phase=" + phase + " time=" + remaining);
    }
    static readonly bool auditFrames=Environment.GetEnvironmentVariable("SUSHI_PARITY")=="1";
    static readonly string tapePath=Environment.GetEnvironmentVariable("SUSHI_TAPE");
    static string[] tape;
    static void ApplyInput(Machine m,string action)
    {
        if (!string.IsNullOrEmpty(tapePath))
        {
            if (tape==null) tape=System.IO.File.ReadAllLines(tapePath);
            action=tape[gameFrames];
        }
        if (releaseFrame > 0 && !releasedBoundary && action == "Z" &&
            m.CurrentProcessType == Machine.TakoyakiProcessType.Customer &&
            m.BoxManager.Boxes[m.BoxManager.CursorPosIdx].PutOnTakoCount == 2)
        {
            if (!heldBoundary) ProbeMark("hold", m.BoxManager.CursorPosIdx);
            heldBoundary = true;
            if (Time.frameCount - probeOrigin + 1 < releaseFrame) action = "WAIT";
            else
            {
                releasedBoundary = true;
                ProbeMark("release", m.BoxManager.CursorPosIdx);
            }
        }
        if (auditFrames) KitchenLink.AuditFrame(m,Takoyaki_Define.GM.CurrentGameTime,action);
        if (action=="Z" || action=="X") { if (PressEdge(action)) m.ControlProcessAdvance(false,action=="X"); }
        else if (action!="WAIT" && PressEdge(action)) m.MoveCursor((Machine.MoveCursorDirection)Enum.Parse(typeof(Machine.MoveCursorDirection),action));
    }
    static string lastTap;
    static int lastTapFrame = -10;
    public static bool PressEdge(string key)
    {
        int frame=Time.frameCount;
        if (lastTap==key && frame==lastTapFrame+1) return false;
        lastTap=key; lastTapFrame=frame; return true;
    }
    public static void End()
    {
        if (finished) return;
        if (rngProbe && rngOrigin >= 0) RecordRandomState(Time.frameCount - rngOrigin + 1);
        ProbeState("end");
        ProbeMark("end",gameFrames);
        finished = true;
        MarkTime("last_play",lastPlayTick);
        MarkTime("result");
        VerifyMute("end");
        int score = Takoyaki_Define.PM.GetAllUserRecordArray(true)[0];
        UnityEngine.Debug.Log("SUSHI result seed=" + seed + " fish=" + fish + " score=" + score + " actions=" + gameFrames);
        if (!(lean && NetworkMenu)) MenuMetrics();
        if (eventDataset) UnityEngine.Debug.Log("SUSHI terminal "+KitchenLink.Observation(Takoyaki_Define.PM.Players[0].Machine,0f));
        RecordProbeTail();
        KitchenLink.Finish(score);
        if (Application.isBatchMode || Environment.GetEnvironmentVariable("SUSHI_AUTOCLOSE") == "1") Application.Quit();
    }
}
