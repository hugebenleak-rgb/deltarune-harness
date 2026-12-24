using System;
using System.IO;
using System.Linq;
using UndertaleModLib;
using UndertaleModLib.Compiler;

// Harness patch: overworld bullets (obj_overworldbulletparent) deal 0 damage.
// The collision handler gml_Object_obj_overworldbulletparent_Other_15 is bypassed:
// its damage paths (scr_damage_all_overworld -> all-at-1 game over, and the single-target
// scr_damage cascade) never run.  The bullets still fly / can still be dodged; it is just
// that the party can no longer be wiped by them (user decision: simplest fix for the
// dark-Ponman overworld room).
var root = Environment.GetEnvironmentVariable("HARNESS_ROOT") ?? Directory.GetCurrentDirectory();
var name = "gml_Object_obj_overworldbulletparent_Other_15";
var exported = Path.Combine(root, @"exported_data\chapter1\code\CodeEntries", name + ".gml");
var src = File.ReadAllText(exported);
if (src.Contains("OVERWORLD_DAMAGE_DISABLED")) {
    Console.WriteLine("OW damage patch already present; aborting");
} else {
    src = "// OVERWORLD_DAMAGE_DISABLED (harness patch: overworld bullets deal 0 damage)\nif (true) { } else {\n" + src + "\n}\n";
    var group = new CodeImportGroup(Data) { AutoCreateAssets = false };
    group.QueueReplace(name, src);
    group.Import();
    var after = Data.Code.ByName(name);
    Console.WriteLine("OW damage disabled: instr=" + after.Instructions.Count + " length=" + after.Length);
}
