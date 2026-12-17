using Mono.Cecil;
using Mono.Cecil.Cil;
using System.Diagnostics;
using System.Security.Cryptography;

if (args.Length != 2) throw new ArgumentException("EngineBuilder <verified research folder> <EngineAgent.cs>");
var managedRel = Path.Combine("Make_it_Sushi_Data", "Managed");
var assemblyRel = Path.Combine(managedRel, "Assembly-CSharp.dll");
var src = Path.GetFullPath(args[0]);
var researchHash = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(Path.Combine(src, assemblyRel))));
if (researchHash != "0CA8C92A52DBAE64112C642F240E2A41939A3070AF41FB7D426A92A934C2D261")
    throw new InvalidDataException("Ranking-disabled research build required.");
var worker = Path.Combine(Path.GetTempPath(), "neural-osushi-worker-" + Guid.NewGuid().ToString("N"));
foreach (var file in Directory.EnumerateFiles(src, "*", SearchOption.AllDirectories))
{
    if (Path.GetExtension(file) == ".log") continue;
    var dest = Path.Combine(worker, Path.GetRelativePath(src, file));
    Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
    File.Copy(file, dest);
}
var managed = Path.Combine(worker, managedRel);
var agentDll = Path.Combine(managed, "SushiResearchAgent.dll");
var sdk = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "dotnet", "sdk", "7.0.102");
var compile = new ProcessStartInfo("dotnet") { UseShellExecute = false };
var refs = new[] {"mscorlib", "System", "System.Core", "netstandard", "Assembly-CSharp", "UnityEngine", "UnityEngine.CoreModule", "UnityEngine.AudioModule", "UnityEngine.InputLegacyModule"};
foreach (var arg in new[] { Path.Combine(sdk,"Roslyn","bincore","csc.dll"), "/nologo", "/nostdlib", "/target:library", "/out:" + agentDll }
    .Concat(refs.Select(r => "/reference:" + Path.Combine(managed,r+".dll"))).Concat(new[] { Path.GetFullPath(args[1]), Path.Combine(Path.GetDirectoryName(Path.GetFullPath(args[1]))!, "PlatePolicy.cs"), Path.Combine(Path.GetDirectoryName(Path.GetFullPath(args[1]))!, "KitchenLink.cs"), Path.Combine(Path.GetDirectoryName(Path.GetFullPath(args[1]))!, "MenuPolicy.cs"), Path.Combine(Path.GetDirectoryName(Path.GetFullPath(args[1]))!, "PrepPolicy.cs"), Path.Combine(Path.GetDirectoryName(Path.GetFullPath(args[1]))!, "StrategyPolicy.cs"), Path.Combine(Path.GetDirectoryName(Path.GetFullPath(args[1]))!, "StrategyInputs.cs") }))
    compile.ArgumentList.Add(arg);
using var compiler = Process.Start(compile)!;
compiler.WaitForExit();
if (compiler.ExitCode != 0) return compiler.ExitCode;
using var resolver = new DefaultAssemblyResolver();
resolver.AddSearchDirectory(managed);
var options = new ReaderParameters { InMemory = true, AssemblyResolver = resolver };
var target = Path.Combine(worker, assemblyRel);
using var game = AssemblyDefinition.ReadAssembly(target, options);
using var agent = AssemblyDefinition.ReadAssembly(agentDll, options);
void Hook(string type, string method, string hook, bool instance, bool replace)
{
    var m = game.MainModule.GetType(type).Methods.Single(x=>x.Name==method);
    var h = agent.MainModule.GetType("EngineAgent").Methods.Single(x=>x.Name==hook);
    var il = m.Body.GetILProcessor();
    var first = m.Body.Instructions[0];
    if (instance) il.InsertBefore(first, il.Create(OpCodes.Ldarg_0));
    il.InsertBefore(first, il.Create(OpCodes.Call, game.MainModule.ImportReference(h)));
    if (replace) il.InsertBefore(first, il.Create(OpCodes.Ret));
}
// The game registers InitOnPlayMode at SubsystemRegistration, before the first scene.
Hook("SteamManager", "InitOnPlayMode", "ConfigureAudio", false, false);
Hook("Scene_Title", "Update", "Title", true, false);
Hook("GS_GameSelectManager", "Update", "Select", false, false);
Hook("Scene_Takoyaki", "Start", "InitialState", false, false);
Hook("Takoyaki_Player", "PlayerControl", "Control", true, true);
Hook("Takoyaki_TakoBox", "OrderEvalution", "RecordServing", true, false);
// Observe actual scoring calls, including bonuses paid after the third piece's animation.
var points = game.MainModule.GetType("Takoyaki_PlayerManager").Methods.Single(m=>m.Name=="SetTakoyakiCnt");
if (points.Parameters.Count!=2 || points.Parameters[1].ParameterType.FullName!="System.Int32")
    throw new InvalidDataException("Unexpected score method signature.");
var scoreIL = points.Body.GetILProcessor();
var entry = points.Body.Instructions[0];
scoreIL.InsertBefore(entry,scoreIL.Create(OpCodes.Ldarg_2));
var recorder = agent.MainModule.GetType("EngineAgent").Methods.Single(m=>m.Name=="RecordPoints");
scoreIL.InsertBefore(entry,scoreIL.Create(OpCodes.Call,game.MainModule.ImportReference(recorder)));
Hook("Takoyaki_GameManager", "GameEnd", "End", false, false);
// The worker never displays a leaderboard. Avoid even the read-only lookup during repeated trials.
var ranking = game.MainModule.GetType("OnlineRankingManager").Methods.Single(m => m.Name == "FindLeaderboard");
if (ranking.ReturnType.FullName != "System.Void") throw new InvalidDataException("Unexpected ranking lookup signature.");
ranking.Body.GetILProcessor().InsertBefore(ranking.Body.Instructions[0], Instruction.Create(OpCodes.Ret));
game.Write(target);
File.WriteAllText(Path.Combine(worker, "research-worker.version"), "startup-mute-v1");
Console.WriteLine(worker);
return 0;
