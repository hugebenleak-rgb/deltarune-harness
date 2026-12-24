using System;
using System.Collections.Generic;
using UndertaleModLib;
using UndertaleModLib.Models;
var want = new HashSet<string> { "spr_bouncebox_spike", "spr_battlebg_spikes", "spr_battlebg_0", "spr_battlebg_1", "spr_battlebg_2", "spr_battlebg_wavechain", "spr_growtangle", "spr_spadebullet" };
foreach (var s in Data.Sprites) {
    if (s == null || s.Name == null) continue;
    var nm = s.Name.Content;
    if (want.Contains(nm)) Console.WriteLine("SPR " + nm + " " + s.Width + "x" + s.Height + " margin=" + s.MarginLeft + "," + s.MarginTop + "," + s.MarginRight + "," + s.MarginBottom);
}
Console.WriteLine("SPR dumped");
