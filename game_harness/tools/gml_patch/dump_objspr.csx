using System;
using System.Collections.Generic;
using UndertaleModLib;
foreach (var o in Data.GameObjects) {
    if (o == null || o.Name == null) continue;
    var nm = o.Name.Content;
    if (nm == "obj_growtangle_bouncer" || nm == "obj_growtangle" || nm == "obj_nonsolid_growtangle" || nm == "obj_regularbullet" || nm == "obj_regularbullet_permanent" || nm == "obj_heart") {
        var sp = o.SpriteIndex;
        Console.WriteLine("OBJ " + nm + " sprite=" + (sp == null ? "-" : sp.Name.Content + " " + sp.Width + "x" + sp.Height));
    }
}
Console.WriteLine("OBJ dumped");
