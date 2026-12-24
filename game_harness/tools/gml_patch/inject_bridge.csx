using System;
using System.IO;
using System.Linq;
using UndertaleModLib;
using UndertaleModLib.Compiler;

// Injects the harness bridge: append game_harness/tools/gml_patch/bridge_append.gml to
// gml_Object_obj_time_Step_1 (verified: the exported GML recompiles to the identical code).
var root = Environment.GetEnvironmentVariable("HARNESS_ROOT") ?? Directory.GetCurrentDirectory();
var name = "gml_Object_obj_time_Step_1";
var exported = Path.Combine(root, @"exported_data\chapter1\code\CodeEntries", name + ".gml");
var bridge = Path.Combine(root, @"game_harness\tools\gml_patch\bridge_append.gml");
var src = File.ReadAllText(exported);
if (src.Contains("harness bridge")) {
    Console.WriteLine("BRIDGE already present in exported source; aborting");
} else {
    src = src.TrimEnd() + "\n\n" + File.ReadAllText(bridge) + "\n";
    var group = new CodeImportGroup(Data) { AutoCreateAssets = false };
    group.QueueReplace(name, src);
    group.Import();
    var after = Data.Code.ByName(name);
    Console.WriteLine("BRIDGE injected: instr=" + after.Instructions.Count + " length=" + after.Length);
}
