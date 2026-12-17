using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Security.Cryptography;

// Copy this tested Steam build into a new sibling of no existing files in TEMP.
// Only a freshly created staging directory is ever written.
string installed = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFilesX86),
    "Steam", "steamapps", "common", "Make it! Sushi");
string relative = Path.Combine("Make_it_Sushi_Data", "Managed", "Assembly-CSharp.dll");
const string originalHash = "46AB26C555B9791EB19E81D12FF74BDE1ADECD34218FD9F4B5A2E7A080879BEB";
byte[] assembly = File.ReadAllBytes(Path.Combine(installed, relative));
string Hash(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes));
if (Hash(assembly) != originalHash) throw new InvalidDataException("Unsupported game build.");
using (var pe = new PEReader(new MemoryStream(assembly, false)))
{
    var reader = pe.GetMetadataReader();
    int Body(string type, string method)
    {
        var td = reader.TypeDefinitions.Select(reader.GetTypeDefinition).Single(t => reader.GetString(t.Name) == type);
        var md = td.GetMethods().Select(reader.GetMethodDefinition).Single(m => reader.GetString(m.Name) == method);
        int rva = md.RelativeVirtualAddress;
        var s = pe.PEHeaders.SectionHeaders.Single(s => rva >= s.VirtualAddress && rva < s.VirtualAddress + s.SizeOfRawData);
        int start = s.PointerToRawData + rva - s.VirtualAddress;
        return start + ((assembly[start] & 3) == 2 ? 1 : (assembly[start+1] >> 4) * 4);
    }
    int upload = Body("OnlineRankingManager", "UploadScore");
    // Consume Initialized's boolean and always fall through to the real failure callback.
    if (assembly[upload+0x6a] != 0x2d || assembly[upload+0x6b] != 0x0c || assembly[upload+0x77] != 0x2a)
        throw new InvalidDataException("Unexpected upload branch.");
    assembly[upload+0x6a] = 0x26;
    assembly[upload+0x6b] = 0;
    // Keep the in-memory result flow. Discard PlayerPrefs.SetString's two arguments.
    int save = Body("SaveDataManager", "_Save");
    if (assembly[save+0x2a] != 0x28) throw new InvalidDataException("Unexpected save call.");
    new byte[] {0x26, 0x26, 0, 0, 0}.CopyTo(assembly, save+0x2a);
}
string target = Path.Combine(Path.GetTempPath(), "neural-osushi-local-" + originalHash[..8]);
if (args.Length == 1 && args[0] == "verify")
{
    if (Hash(File.ReadAllBytes(Path.Combine(target, relative))) != Hash(assembly))
        throw new InvalidDataException("Research assembly mismatch.");
    Console.WriteLine(target);
    return;
}
if (args.Length != 0 || Directory.Exists(target)) throw new IOException("Use verify for an existing research copy.");
string staging = target + "-" + Guid.NewGuid().ToString("N");
Directory.CreateDirectory(staging);
foreach (var source in Directory.EnumerateFiles(installed, "*", SearchOption.AllDirectories))
{
    string rel = Path.GetRelativePath(installed, source);
    string dest = Path.Combine(staging, rel);
    Directory.CreateDirectory(Path.GetDirectoryName(dest)!);
    if (rel == relative) File.WriteAllBytes(dest, assembly);
    else File.Copy(source, dest);
}
Directory.Move(staging, target);
Console.WriteLine($"Research assembly SHA256 {Hash(assembly)}");
Console.WriteLine(target);
