using System.Reflection.Emit;
using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Reflection.PortableExecutable;
using System.Text.RegularExpressions;

if (args.Length == 2 && args[1] == "order-probe") return OrderProbe.Run(args[0]);
if (args.Length != 3 || args[1] is not ("calls" or "members" or "flow"))
{
    Console.Error.WriteLine("Inspect <assembly> calls|members|flow <regex>");
    return 2;
}
using var file = File.OpenRead(args[0]);
using var pe = new PEReader(file);
var reader = pe.GetMetadataReader();
var pattern = new Regex(args[2], RegexOptions.IgnoreCase);
var ops = typeof(OpCodes).GetFields().Select(f => (OpCode)f.GetValue(null)!)
    .ToDictionary(o => unchecked((ushort)o.Value));

string Name(EntityHandle h)
{
    switch (h.Kind)
    {
        case HandleKind.TypeDefinition:
            var t = reader.GetTypeDefinition((TypeDefinitionHandle)h);
            var outer = t.GetDeclaringType();
            return (outer.IsNil ? "" : Name(outer) + "+") + reader.GetString(t.Name);
        case HandleKind.TypeReference:
            var tr = reader.GetTypeReference((TypeReferenceHandle)h);
            return reader.GetString(tr.Namespace) + "." + reader.GetString(tr.Name);
        case HandleKind.MethodDefinition:
            var m = reader.GetMethodDefinition((MethodDefinitionHandle)h);
            return Name(m.GetDeclaringType()) + "." + reader.GetString(m.Name);
        case HandleKind.FieldDefinition:
            var fd = reader.GetFieldDefinition((FieldDefinitionHandle)h);
            return Name(fd.GetDeclaringType()) + "." + reader.GetString(fd.Name);
        case HandleKind.MemberReference:
            var r = reader.GetMemberReference((MemberReferenceHandle)h);
            return Name(r.Parent) + "." + reader.GetString(r.Name);
        case HandleKind.MethodSpecification:
            return Name(reader.GetMethodSpecification((MethodSpecificationHandle)h).Method);
        default: return h.Kind.ToString();
    }
}

foreach (var th in reader.TypeDefinitions)
{
    var td = reader.GetTypeDefinition(th);
    if (args[1] == "members")
    {
        if (!pattern.IsMatch(Name(th))) continue;
        Console.WriteLine(Name(th));
        Console.WriteLine("  fields: " + string.Join(", ", td.GetFields().Select(h => reader.GetString(reader.GetFieldDefinition(h).Name))));
        Console.WriteLine("  methods: " + string.Join(", ", td.GetMethods().Select(h => reader.GetString(reader.GetMethodDefinition(h).Name))));
        continue;
    }
    foreach (var mh in td.GetMethods())
    {
        var md = reader.GetMethodDefinition(mh);
        if (md.RelativeVirtualAddress == 0) continue;
        var source = Name(mh);
        bool flow = args[1] == "flow";
        if (flow && !pattern.IsMatch(source)) continue;
        if (flow) Console.WriteLine(source);
        var il = pe.GetMethodBody(md.RelativeVirtualAddress).GetILReader();
        while (il.RemainingBytes > 0)
        {
            int offset = il.Offset;
            ushort code = il.ReadByte();
            if (code == 0xfe) code = (ushort)(0xfe00 | il.ReadByte());
            var op = ops[code];
            if (op.OperandType == OperandType.InlineMethod)
            {
                var target = Name(MetadataTokens.EntityHandle(il.ReadInt32()));
                var edge = $"{source} -> {target}";
                if (flow || pattern.IsMatch(edge)) Console.WriteLine($"{edge} @ IL_{offset:x4} ({op.Name})");
                continue;
            }
            if (flow)
            {
                var operand = il;
                var value = op.OperandType switch
                {
                    OperandType.InlineBrTarget => (offset + op.Size + 4 + operand.ReadInt32()).ToString("x4"),
                    OperandType.ShortInlineBrTarget => (offset + op.Size + 1 + operand.ReadSByte()).ToString("x4"),
                    OperandType.InlineI => operand.ReadInt32().ToString(),
                    OperandType.ShortInlineI => operand.ReadSByte().ToString(),
                    OperandType.ShortInlineR => operand.ReadSingle().ToString(),
                    OperandType.InlineField => Name(MetadataTokens.EntityHandle(operand.ReadInt32())),
                    _ => ""
                };
                Console.WriteLine($"  {offset:x4} {op.Name} {value}");
            }
            int size = op.OperandType switch
            {
                OperandType.InlineNone => 0,
                OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar => 1,
                OperandType.InlineVar => 2,
                OperandType.InlineI8 or OperandType.InlineR => 8,
                OperandType.InlineSwitch => checked(4 * il.ReadInt32()),
                _ => 4
            };
            il.Offset += size;
        }
    }
}
return 0;
