using System;
using System.Collections.Generic;
using System.IO;

// Dump the object parent chain for every object whose ancestry includes a known
// bullet base (obj_collidebullet / obj_bulletparent) or that is in the watch list.
var want = new HashSet<string> {
    "obj_heart", "obj_collidebullet", "obj_bulletparent", "obj_chainpiece", "obj_wavechain",
    "obj_finalchain", "obj_skychain", "obj_fadechain", "obj_chainking", "obj_growtangle_bouncer",
    "obj_regularbullet", "obj_regularbullet_permanent", "obj_growtangle", "obj_nonsolid_growtangle",
    "obj_battlesolid", "obj_heartshaper", "obj_chain_of_hell", "obj_overworldbulletparent",
    "obj_bulletparent", "obj_skychainb", "obj_growtangle_bouncer"
};
var lines = new List<string>();
foreach (var o in Data.GameObjects) {
    if (o == null || o.Name == null) continue;
    var nm = o.Name.Content;
    var chain = new List<string>();
    var p = o.ParentId;
    int guard = 0;
    while (p != null && guard < 12) {
        chain.Add(p.Name != null ? p.Name.Content : "?");
        p = p.ParentId;
        guard++;
    }
    bool hit = want.Contains(nm) || chain.Contains("obj_collidebullet") || chain.Contains("obj_bulletparent");
    if (hit) lines.Add(nm + " -> " + string.Join(" -> ", chain));
}
lines.Sort();
File.WriteAllLines(Path.Combine(root, "game_harness", "runs", "_restart", "obj_parents.txt"), lines);
Console.WriteLine("PARENTS dumped: " + lines.Count);

