using System.Reflection;
using System.Runtime.Loader;

// Exercise only the data-to-data comparison overload in the purchased assembly.
internal static class OrderProbe
{
    public static int Run(string file)
    {
        var path = Path.GetFullPath(file);
        var context = new AssemblyLoadContext("LocalGameData", true);
        try
        {
            context.Resolving += (ctx, name) =>
            {
                var candidate = Path.Combine(Path.GetDirectoryName(path)!, name.Name + ".dll");
                return File.Exists(candidate) ? ctx.LoadFromAssemblyPath(candidate) : null;
            };
            var game = context.LoadFromAssemblyPath(path);
            var order = game.GetType("Takoyaki_Order+OrderData", true)!;
            var compare = order.GetMethod("CheckSame", new[] { order })!;
            var baseType = order.GetField("baseType")!;
            var topping = order.GetField("toppingType")!;
            object Make(int a, int b)
            {
                var value = Activator.CreateInstance(order, true)!;
                baseType.SetValue(value, Enum.ToObject(baseType.FieldType, a));
                topping.SetValue(value, Enum.ToObject(topping.FieldType, b));
                return value;
            }
            var samples = (from a in Enumerable.Range(0, 2) from b in Enumerable.Range(0, 2)
                           select Make(a,b)).ToArray();
            int checks = 0;
            for (int i = 0; i < samples.Length; i++)
            for (int j = 0; j < samples.Length; j++)
            {
                bool actual = (bool)compare.Invoke(samples[i], new[] { samples[j] })!;
                if (actual != (i == j)) throw new InvalidOperationException($"Unexpected comparison {i}, {j}");
                checks++;
            }
            Console.WriteLine($"{checks} comparisons passed using {order.FullName}.{compare.Name} from the installed DLL.");
            return 0;
        }
        finally { context.Unload(); }
    }
}
