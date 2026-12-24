// NOTE: __HARNESS_ROOT__ is replaced with your absolute harness root at build time
// (see build_bridge.py in this folder); the bridge writes its runtime files to
// __HARNESS_ROOT__\game_harness\runtime\ .
// ===== harness bridge (appended to gml_Object_obj_time_Step_1) =====
// Writes the live room state (room, player, wall grid, interactables) for the harness.
if (!variable_global_exists("harness_frame")) global.harness_frame = 0;
if (!variable_global_exists("harness_dlg")) global.harness_dlg = "";
global.harness_frame += 1;
if ((global.harness_frame mod 8) == 0) {
    var __hf = file_text_open_write("__HARNESS_ROOT__\\game_harness\\runtime\\room_state.txt");
    if (__hf >= 0) {
        file_text_write_string(__hf, "room=" + string(room_get_name(room))); file_text_writeln(__hf);
        file_text_write_string(__hf, "plot=" + string(global.plot)); file_text_writeln(__hf);
        file_text_write_string(__hf, "size=" + string(room_width) + "," + string(room_height)); file_text_writeln(__hf);
        file_text_write_string(__hf, "facing=" + string(global.facing)); file_text_writeln(__hf);
        if (instance_exists(obj_mainchara)) {
            file_text_write_string(__hf, "player=" + string(floor(obj_mainchara.x)) + "," + string(floor(obj_mainchara.y))); file_text_writeln(__hf);
        }
        file_text_write_string(__hf, "grid=20," + string(room_width) + "," + string(room_height)); file_text_writeln(__hf);
        var __gy = 10;
        while (__gy < room_height) {
            var __row = "";
            var __gx = 10;
            while (__gx < room_width) {
                if (collision_point(__gx, __gy, obj_solidblock, true, true) != noone) { __row += "#"; } else { __row += "."; }
                __gx += 20;
            }
            file_text_write_string(__hf, __row); file_text_writeln(__hf);
            __gy += 20;
        }
        with (obj_interactable) {
            file_text_write_string(__hf, "obj=" + object_get_name(object_index) + "," + string(floor(x)) + "," + string(floor(y)) + "," + string(bbox_left) + "," + string(bbox_top) + "," + string(bbox_right) + "," + string(bbox_bottom)); file_text_writeln(__hf);
        }
        with (obj_interactablesolid) {
            file_text_write_string(__hf, "obj=" + object_get_name(object_index) + "," + string(floor(x)) + "," + string(floor(y)) + "," + string(bbox_left) + "," + string(bbox_top) + "," + string(bbox_right) + "," + string(bbox_bottom)); file_text_writeln(__hf);
        }
        with (obj_savepoint) {
            file_text_write_string(__hf, "obj=" + object_get_name(object_index) + "," + string(floor(x)) + "," + string(floor(y)) + "," + string(bbox_left) + "," + string(bbox_top) + "," + string(bbox_right) + "," + string(bbox_bottom)); file_text_writeln(__hf);
        }
        with (obj_doorparent) {
            file_text_write_string(__hf, "obj=" + object_get_name(object_index) + "," + string(floor(x)) + "," + string(floor(y)) + "," + string(bbox_left) + "," + string(bbox_top) + "," + string(bbox_right) + "," + string(bbox_bottom)); file_text_writeln(__hf);
        }
        // v8: obj_marker (scr_dark_marker) = the forest maze's Lancer/Susie hint figures.
        // The text-only model cannot see the screen: export WHO stands WHERE, plus the
        // maze flags (291=correct-step counter, 292=wrong streak, 293=deadend visits).
        with (obj_marker) {
            file_text_write_string(__hf, "marker=" + string(floor(x)) + "," + string(floor(y)) + "," + string(sprite_get_name(sprite_index))); file_text_writeln(__hf);
        }
        // maze1's Lancer is NOT an obj_marker: the forest maze controller itself takes the
        // spr_lancer_dt sprite at (x=160/400, y=260).  maze2's Susie is an obj_marker and
        // its Lancer is the controller at x=120/280/440.
        with (obj_forestmaze_controller) {
            if (sprite_index == spr_lancer_dt) {
                file_text_write_string(__hf, "marker=" + string(floor(x)) + "," + string(floor(y)) + "," + string(sprite_get_name(sprite_index))); file_text_writeln(__hf);
            }
        }
        if (variable_global_exists("flag")) {
            file_text_write_string(__hf, "flags=" + string(global.flag[291]) + "," + string(global.flag[292]) + "," + string(global.flag[293]) + "," + string(global.flag[294])); file_text_writeln(__hf);
        }
        // v20: the game's OWN interaction state machine — dialogue/menu/cutscene detection
        // must not depend on the screenshot heuristic (black & white scenes like the preroof
        // bridge / card castle fool it: 2026-12-24 19:26 the preroof white lines read as
        // "dialogue_box" and the C-hold dialogue opened the pause menu at preroof).
        // global.interact: 0 free, 1 talking/dialogue, 2 encounter, 3 cutscene/scripted
        // event, 5 pause menu, 6 item-use animation.  global.menuno = menu page.
        // txt = live obj_writer count (textbox/writer instances in the room/battle).
        var __it = -1;
        if (variable_global_exists("interact")) __it = global.interact;
        var __mn = -1;
        if (variable_global_exists("menuno")) __mn = global.menuno;
        file_text_write_string(__hf, "interact=" + string(__it) + "," + string(__mn) + "," + string(instance_number(obj_writer))); file_text_writeln(__hf);
        // ---- game-over state (source, v6): DEVICE_FAILURE stage + DEVICE_CHOICE selection ----
        // PLACE_FAILURE room: DEVICE_FAILURE.EVENT (0..28), global.choice (-1 undecided/0 yes-retry/1 no-giveup),
        // DEVICE_CHOICE.CURX (-1 heart in the middle / 0 yes / 1 no).  The harness picks 是 from this state
        // instead of parsing the dialogue text.
        var __dfv = instance_find(DEVICE_FAILURE, 0);
        if (__dfv != noone) {
            var __dcv = instance_find(DEVICE_CHOICE, 0);
            var __dcur = -9;
            if (__dcv != noone) __dcur = __dcv.CURX;
            var __dch = -9;
            if (variable_global_exists("choice")) __dch = global.choice;
            file_text_write_string(__hf, "death=" + string(__dfv.EVENT) + "," + string(__dch) + "," + string(__dcur) + "," + string(__dcv != noone)); file_text_writeln(__hf);
        }
        // ---- battle feedback (v2): enemy HP/ATK + K.Round crown/milk meters ----
        if (variable_global_exists("monsterhp")) {
            var __mi;
            var __mhs = "";
            var __mms = "";
            var __mas = "";
            for (__mi = 0; __mi < 3; __mi += 1) {
                __mhs += string(global.monsterhp[__mi]) + ";";
                __mms += string(global.monstermaxhp[__mi]) + ";";
                __mas += string(global.monsterat[__mi]) + ";";
            }
            file_text_write_string(__hf, "mhp=" + __mhs); file_text_writeln(__hf);
            file_text_write_string(__hf, "mmax=" + __mms); file_text_writeln(__hf);
            file_text_write_string(__hf, "mat=" + __mas); file_text_writeln(__hf);
        }
        if (instance_exists(obj_checkers_enemy)) {
            var __be = instance_find(obj_checkers_enemy, 0);
            file_text_write_string(__hf, "boss=" + string(__be.myself) + "," + string(__be.crown) + "," + string(__be.milk_counter) + "," + string(__be.bowcounter) + "," + string(__be.attacked) + "," + string(__be.secondtime)); file_text_writeln(__hf);
        }
        // ---- dialogue text (v3): all pages of the current/last NPC dialogue ----
        if (instance_exists(obj_writer)) {
            var __dp = "";
            var __di;
            for (__di = 0; __di < 100; __di += 1) {
                var __pg = obj_writer.nstring[__di];
                if (is_string(__pg) && string_length(__pg) > 0) {
                    if (__dp != "") __dp += " | ";
                    __dp += string_replace_all(string_replace_all(string_replace_all(__pg, chr(10), " "), chr(13), " "), "#", " / ");
                }
            }
            if (__dp != "") global.harness_dlg = __dp;
        }
        if (variable_global_exists("harness_dlg")) {
            if (global.harness_dlg != "") {
                file_text_write_string(__hf, "dlg=" + global.harness_dlg); file_text_writeln(__hf);
            }
        }
        // ---- battle state from the game's own variables (v10): whose turn it is + the
        // command-menu cursor (bmenucoord[0][charturn]) + party HP + tension.  The
        // screenshot yellow-block cursor detection was flaky (2026-12-24 step 4653: read
        // 4 while the cursor was 0 -> "Ralsei阅读了手册" instead of heal_prayer).
        // battle=<myfight>,<mnfight>,<charturn>,<char_id>,<bmenuno>,<c0>,<c1>,<c2>,<c3>,<c4>,<tension>,<s0char>:<hp>:<max>,<s1...>,<s2...>
        if (variable_global_exists("myfight") && variable_global_exists("charturn") && variable_global_exists("bmenuno") && variable_global_exists("bmenucoord")) {
            var __bct = global.charturn;
            // charturn is a stale 3 at the file select / outside a battle -> global.char[3]
            // is out of range (3) and crashed the game with "Code Error" (gml_Object_obj_time_Step_1).
            if (__bct < 0 || __bct > 2) __bct = 0;
            var __bt = string(global.myfight) + "," + string(global.mnfight) + "," + string(__bct) + "," + string(global.char[__bct]) + "," + string(global.bmenuno);
            var __bi;
            for (__bi = 0; __bi < 5; __bi += 1) {
                __bt += "," + string(global.bmenucoord[__bi][__bct]);
            }
            __bt += "," + string(global.tension);
            for (__bi = 0; __bi < 3; __bi += 1) {
                var __chp = 0;
                var __chm = 0;
                if (__bi + 1 < array_length(global.hp)) __chp = global.hp[__bi + 1];
                if (__bi + 1 < array_length(global.maxhp)) __chm = global.maxhp[__bi + 1];
                __bt += "," + string(global.char[__bi]) + ":" + string(__chp) + ":" + string(__chm);
            }
            file_text_write_string(__hf, "battle=" + __bt); file_text_writeln(__hf);
        }
        // ---- v15: LIVE battle options straight from the game's own tables ----
        // The menu options change every battle / every turn, so the harness must never
        // hard-code them.  Exported per 8 frames:
        //   enem=<slot>,<hp>,<maxhp>,<atk>,<mercymod>,<mercymax>,<status>,<name>
        //   act=<enemy>,<slot>,<cost_tension>,<actactor>,<name>   (only canact != 0)
        //   spell=<char_id>,<slot>,<spell_id>,<cost_tension>,<target>,<usable>,<nameb>,<name>
        //   item=<slot>,<item_id>,<name>,<itemtarget>,<usable>
        //   bossid=<slot>,<monstertype>,<encounterno>
        // target: 1 = party member (choose target), 2 = enemy, 0 = no target.
        // actactor: 1/0 = Kris, 2 = Susie, 3 = Ralsei, 4 = Susie + Ralsei (Step_0 ACT confirm).
        if (variable_global_exists("monster") && variable_global_exists("spell") && variable_global_exists("item")) {
            var __oi = 0;
            for (__oi = 0; __oi < 3; __oi += 1) {
                var __oep = 0;
                if (__oi < array_length(global.monster)) __oep = global.monster[__oi];
                if (__oep == 1) {
                    var __ohp = 0;
                    var __omhp = 0;
                    var __oatk = 0;
                    var __omed = 0;
                    var __omem = 0;
                    var __omst = 0;
                    var __oname = "";
                    if (variable_global_exists("monsterhp")) __ohp = global.monsterhp[__oi];
                    if (variable_global_exists("monstermaxhp")) __omhp = global.monstermaxhp[__oi];
                    if (variable_global_exists("monsterat")) __oatk = global.monsterat[__oi];
                    if (variable_global_exists("mercymod")) __omed = global.mercymod[__oi];
                    if (variable_global_exists("mercymax")) __omem = global.mercymax[__oi];
                    if (variable_global_exists("monsterstatus")) __omst = global.monsterstatus[__oi];
                    if (variable_global_exists("monstername")) __oname = string(global.monstername[__oi]);
                    file_text_write_string(__hf, "enem=" + string(__oi) + "," + string(__ohp) + "," + string(__omhp) + "," + string(__oatk) + "," + string(__omed) + "," + string(__omem) + "," + string(__omst) + "," + __oname); file_text_writeln(__hf);
                    if (variable_global_exists("canact") && variable_global_exists("actname")) {
                        var __os = 0;
                        for (__os = 0; __os < 6; __os += 1) {
                            if (global.canact[__oi][__os] != 0) {
                                var __oac = 0;
                                var __oaa = 0;
                                if (variable_global_exists("actcost")) __oac = global.actcost[__oi][__os];
                                if (variable_global_exists("actactor")) __oaa = global.actactor[__oi][__os];
                                file_text_write_string(__hf, "act=" + string(__oi) + "," + string(__os) + "," + string(__oac) + "," + string(__oaa) + "," + string(global.actname[__oi][__os])); file_text_writeln(__hf);
                            }
                        }
                    }
                }
            }
            var __oc = 0;
            for (__oc = 1; __oc <= 3; __oc += 1) {
                var __osp = 0;
                for (__osp = 0; __osp < 12; __osp += 1) {
                    var __osid = global.spell[__oc][__osp];
                    if (__osid != 0) {
                        var __osc = 0;
                        var __ost = 0;
                        var __osu = 0;
                        var __osnb = "";
                        var __osn = "";
                        if (variable_global_exists("spellcost")) __osc = global.spellcost[__oc][__osp];
                        if (variable_global_exists("spelltarget")) __ost = global.spelltarget[__oc][__osp];
                        if (variable_global_exists("spellusable")) __osu = global.spellusable[__oc][__osp];
                        if (variable_global_exists("spellnameb")) __osnb = string(global.spellnameb[__oc][__osp]);
                        if (variable_global_exists("spellname")) __osn = string(global.spellname[__oc][__osp]);
                        file_text_write_string(__hf, "spell=" + string(__oc) + "," + string(__osp) + "," + string(__osid) + "," + string(__osc) + "," + string(__ost) + "," + string(__osu) + "," + __osnb + "," + __osn); file_text_writeln(__hf);
                    }
                }
            }
            // item names come from the game's own scr_itemname()/global.itemname table;
            // target kind + usable from scr_iteminfo(global.item[slot]).
            scr_itemname();
            var __oit = 0;
            for (__oit = 0; __oit < 12; __oit += 1) {
                if (__oit < array_length(global.item) && global.item[__oit] != 0) {
                    scr_iteminfo(global.item[__oit]);
                    var __oin = "";
                    if (variable_global_exists("itemname")) __oin = string(global.itemname[__oit]);
                    file_text_write_string(__hf, "item=" + string(__oit) + "," + string(global.item[__oit]) + "," + __oin + "," + string(itemtarget) + "," + string(usable)); file_text_writeln(__hf);
                }
            }
            if (variable_global_exists("encounterno")) {
                var __obs = "";
                for (__oi = 0; __oi < 3; __oi += 1) {
                    var __obt = 0;
                    if (variable_global_exists("monstertype")) __obt = global.monstertype[__oi];
                    if (__obs != "") __obs += ";";
                    __obs += string(__oi) + ":" + string(__obt);
                }
                file_text_write_string(__hf, "bossid=" + __obs + "," + string(global.encounterno)); file_text_writeln(__hf);
            }
        }

        file_text_write_string(__hf, "end"); file_text_writeln(__hf);
        file_text_close(__hf);
    }
}

// ===== bullet bridge (v4): exact battle data, rewritten every game frame while a
// dodge heart exists (the CV reflex falls back to screen analysis when this is missing) =====
// v16: `bl=` gains mdx,mdy = the bullet's ACTUAL displacement since the previous frame.
// King's chain pieces (obj_chainpiece / obj_skychain / obj_fadechain ...) are moved by
// their controller (x/y rewritten each frame) so hspeed=vspeed=0 — the planner saw them
// as stationary and stood in the chain.  With mdx/mdy the planner extrapolates them.
if (instance_exists(obj_heart)) {
    if (!variable_global_exists("harness_bmap") || global.harness_bmap == -1) global.harness_bmap = ds_map_create();
    var __bf = file_text_open_write("__HARNESS_ROOT__\\game_harness\\runtime\\bullets.txt");
    if (__bf >= 0) {
        file_text_write_string(__bf, "room=" + string(room_get_name(room))); file_text_writeln(__bf);
        with (obj_heart) {
            file_text_write_string(__bf, "soul=" + string(x) + "," + string(y) + "," + string(bbox_left) + "," + string(bbox_top) + "," + string(bbox_right) + "," + string(bbox_bottom) + "," + string(wspeed)); file_text_writeln(__bf);
        }
        with (obj_battlesolid) {
            file_text_write_string(__bf, "wall=" + string(bbox_left) + "," + string(bbox_top) + "," + string(bbox_right) + "," + string(bbox_bottom)); file_text_writeln(__bf);
        }
        // v17: King's chain attacks use obj_nonsolid_growtangle as the movement box — it is
        // NOT an obj_battlesolid, so `wall=` is empty and the planner (which needs an inner
        // box) returned None and fell back to the poor CV planner.  Export the heart's
        // reachable bbox from the same clamp formula as obj_nonsolid_growtangle_Step_2:
        //   heart.x in [x - sw/2 + 5, x + sw/2 - 22]  -> bbox [l+7, r-5] (bbox = x+2..x+17)
        if (instance_exists(obj_nonsolid_growtangle)) {
            with (obj_nonsolid_growtangle) {
                var __nl = x - (sprite_width / 2) + 7;
                var __nt = y - (sprite_height / 2) + 7;
                var __nr = x + (sprite_width / 2) - 5;
                var __nb = y + (sprite_height / 2) - 5;
                if (__nr - __nl >= 20 && __nb - __nt >= 20) {
                    file_text_write_string(__bf, "box=" + string(__nl) + "," + string(__nt) + "," + string(__nr) + "," + string(__nb)); file_text_writeln(__bf);
                }
            }
        }
        with (obj_bulletparent) {
            if (visible && sprite_index != -1) {
                var __bmdx = 0;
                var __bmdy = 0;
                if (ds_map_exists(global.harness_bmap, id)) {
                    // NOTE: ds_map_find_value, NOT the `map[? key]` accessor: the accessor
                    // compiled but crashed the game at runtime ("trying to index a variable
                    // which is not an array", 2026-12-24 15:50 King dodge phase) — the old
                    // GMS runtime / UndertaleModTool compiler does not support it here.
                    var __bprev = ds_map_find_value(global.harness_bmap, id);
                    var __bpp = string_split(string(__bprev), ",");
                    if (array_length(__bpp) >= 2) {
                        __bmdx = x - real(__bpp[0]);
                        __bmdy = y - real(__bpp[1]);
                    }
                }
                ds_map_set(global.harness_bmap, id, string(x) + "," + string(y));
                // v18: dmg=1 only for objects that can actually hurt the heart — the heart's
                // only collision event is with obj_collidebullet (+ children): regular bullets,
                // permanent big spades, skychain, fadechain, growtangle_bouncer.  Chain visuals
                // (chainpiece / wavechain / finalchain / chainking) are parented to
                // obj_bulletparent only -> dmg=0.
                var __bdmg = 0;
                if (object_index == obj_collidebullet || object_is_ancestor(object_index, obj_collidebullet)) __bdmg = 1;
                file_text_write_string(__bf, "bl=" + string(object_get_name(object_index)) + "," + string(x) + "," + string(y) + "," + string(bbox_left) + "," + string(bbox_top) + "," + string(bbox_right) + "," + string(bbox_bottom) + "," + string(hspeed) + "," + string(vspeed) + "," + string(__bmdx) + "," + string(__bmdy) + "," + string(__bdmg)); file_text_writeln(__bf);
            }
        }
        file_text_write_string(__bf, "end"); file_text_writeln(__bf);
        file_text_close(__bf);
    }
} else {
    // no dodge heart: drop the previous-position map (dead instance ids accumulate)
    if (variable_global_exists("harness_bmap")) {
        if (global.harness_bmap != -1) {
            ds_map_destroy(global.harness_bmap);
            global.harness_bmap = -1;
        }
    }
}

// ===== overworld bullet bridge (v5): every frame while overworld bullets exist =====
// runtime/overworld.txt: player bbox/battlemode + every obj_overworldbulletparent (active/damage).
if (instance_exists(obj_overworldbulletparent)) {
    var __of = file_text_open_write("__HARNESS_ROOT__\\game_harness\\runtime\\overworld.txt");
    if (__of >= 0) {
        file_text_write_string(__of, "room=" + string(room_get_name(room))); file_text_writeln(__of);
        with (obj_mainchara) {
            file_text_write_string(__of, "player=" + string(floor(x)) + "," + string(floor(y)) + "," + string(bbox_left) + "," + string(bbox_top) + "," + string(bbox_right) + "," + string(bbox_bottom) + "," + string(battlemode)); file_text_writeln(__of);
        }
        var __oact;
        var __odmg;
        with (obj_overworldbulletparent) {
            __oact = 0;
            if (variable_instance_exists(id, "active")) __oact = active;
            __odmg = 0;
            if (variable_instance_exists(id, "damage")) __odmg = damage;
            file_text_write_string(__of, "wb=" + string(object_get_name(object_index)) + "," + string(floor(x)) + "," + string(floor(y)) + "," + string(bbox_left) + "," + string(bbox_top) + "," + string(bbox_right) + "," + string(bbox_bottom) + "," + string(__oact) + "," + string(__odmg)); file_text_writeln(__of);
        }
        file_text_write_string(__of, "end"); file_text_writeln(__of);
        file_text_close(__of);
    }
}

// ===== v11: direct battle command executor (JSON plan -> game action, no cursor) =====
// The harness validates the model's JSON battle orders (commands / spells / targets /
// total TP cost) and writes ONE action for the current actor to runtime/battle_cmd.txt:
//   seq|actor_char_id|charaction|faceaction|charspecial|chartarget|tp_delta|heal_delta
// At the command menu (myfight==0 && bmenuno==0) with the right actor, the bridge applies
// it straight to the game's action variables and advances via scr_nexthero().  Menus and
// icons stay untouched; cursor keys are never used.  Values mirror the game's own confirm
// paths: FIGHT ca=1 fa=1; MAGIC ca=2 fa=2 cs=spell_id tp=-cost; SPARE ca=2 fa=10 cs=100;
// DEFEND ca=10 fa=4 heal=40 (scr_tensionheal(40) = +16% TP, 40/2.5).
if (variable_global_exists("myfight") && variable_global_exists("bmenuno") && variable_global_exists("charturn")) {
    if (global.myfight == 0 && global.bmenuno == 0 && instance_exists(obj_battlecontroller)) {
        var __hcmd = "__HARNESS_ROOT__\\game_harness\\runtime\\battle_cmd.txt";
        if (file_exists(__hcmd)) {
            var __hcf = file_text_open_read(__hcmd);
            if (__hcf >= 0) {
                var __hraw = "";
                var __hguard = 0;
                while (!file_text_eof(__hcf) && __hguard < 32) {
                    __hraw += file_text_read_string(__hcf);
                    file_text_readln(__hcf);
                    __hguard += 1;
                }
                file_text_close(__hcf);
                var __hparts = string_split(__hraw, "|");
                if (array_length(__hparts) >= 8) {
                    var __hseq = real(__hparts[0]);
                    if (!variable_global_exists("harness_cmd_seq")) global.harness_cmd_seq = -1;
                    var __hct = global.charturn;
                    // v12: optional trailing fields for ACT / ITEM (harness v15):
                    //   ...|act_enemy|act_slot|item_id   (act_enemy=-1 & item_id=0 for plain commands)
                    var __hact_enemy = -1;
                    var __hact_slot = 0;
                    var __hitem = 0;
                    if (array_length(__hparts) >= 11) {
                        __hact_enemy = real(__hparts[8]);
                        __hact_slot = real(__hparts[9]);
                        __hitem = real(__hparts[10]);
                    }
                    if (__hseq != global.harness_cmd_seq && global.char[__hct] == real(__hparts[1]) && __hact_enemy < 0 && __hitem <= 0) {
                        var __hheal = real(__hparts[7]);
                        if (__hheal > 0) scr_tensionheal(__hheal);
                        global.charaction[__hct] = real(__hparts[2]);
                        global.faceaction[__hct] = real(__hparts[3]);
                        global.charspecial[__hct] = real(__hparts[4]);
                        global.chartarget[__hct] = real(__hparts[5]);
                        global.tension += real(__hparts[6]);
                        global.harness_cmd_seq = __hseq;
                        // scr_nexthero() touches tempitem (an INSTANCE var of
                        // obj_battlecontroller); calling it from obj_time's scope crashed
                        // with "Variable Index [0] out of range [0] - -1.tempitem".
                        // Run it with the battle controller as self.
                        with (obj_battlecontroller)
                        {
                            scr_nexthero();
                        }
                    }
                }
            }
        }
    }
}

// ===== v12: ACT / ITEM through the same direct command file (harness v15) =====
// Extended fields: seq|actor|ca|fa|cs|ct|tp_delta|heal_delta|act_enemy|act_slot|item_id
// ACT  (act_enemy >= 0): mirrors the battlecontroller bmenuno==9 confirm path:
//      monsterinstance[enemy].acting = act_slot+1; acting[0]=1; acting[charpos[1/2]] for
//      actactor 2/3/4; faceaction=6 & charaction=9 for every acting slot; tension -= cost.
// ITEM (item_id > 0): mirrors scr_itemconsumeb(): fa=3, ca=4, cs=item+200, removes the
//      first matching tempitem slot of the current actor, then scr_nexthero().
if (variable_global_exists("myfight") && variable_global_exists("bmenuno") && variable_global_exists("charturn")) {
    if (global.myfight == 0 && global.bmenuno == 0 && instance_exists(obj_battlecontroller)) {
        var __hcmd2 = "__HARNESS_ROOT__\\game_harness\\runtime\\battle_cmd.txt";
        if (file_exists(__hcmd2)) {
            var __hcf2 = file_text_open_read(__hcmd2);
            if (__hcf2 >= 0) {
                var __hraw2 = "";
                var __hguard2 = 0;
                while (!file_text_eof(__hcf2) && __hguard2 < 32) {
                    __hraw2 += file_text_read_string(__hcf2);
                    file_text_readln(__hcf2);
                    __hguard2 += 1;
                }
                file_text_close(__hcf2);
                var __hp2 = string_split(__hraw2, "|");
                if (array_length(__hp2) >= 11) {
                    var __hs2 = real(__hp2[0]);
                    if (!variable_global_exists("harness_cmd_seq")) global.harness_cmd_seq = -1;
                    var __hct2 = global.charturn;
                    var __hae = real(__hp2[8]);
                    var __has = real(__hp2[9]);
                    var __him = real(__hp2[10]);
                    if (__hs2 != global.harness_cmd_seq && global.char[__hct2] == real(__hp2[1]) && (__hae >= 0 || __him > 0)) {
                        if (__hae >= 0 && __hae <= 2 && __has >= 0 && __has <= 5 && __him <= 0) {
                            global.tension += real(__hp2[6]);
                            global.tensionselect = 0;
                            if (instance_exists(global.monsterinstance[__hae])) {
                                global.monsterinstance[__hae].acting = __has + 1;
                            }
                            global.acting[0] = 1;
                            var __haa = 0;
                            if (variable_global_exists("actactor")) __haa = global.actactor[__hae][__has];
                            with (obj_battlecontroller) {
                                if (__haa == 2) global.acting[charpos[1]] = 1;
                                if (__haa == 3) global.acting[charpos[2]] = 1;
                                if (__haa == 4) { global.acting[2] = 1; global.acting[1] = 1; }
                            }
                            var __hi2 = 0;
                            for (__hi2 = 0; __hi2 < 3; __hi2 += 1) {
                                if (global.acting[__hi2] == 1) {
                                    global.faceaction[__hi2] = 6;
                                    global.charaction[__hi2] = 9;
                                }
                            }
                            global.harness_cmd_seq = __hs2;
                            with (obj_battlecontroller) {
                                scr_nexthero();
                            }
                        } else if (__him > 0) {
                            global.harness_cmd_seq = __hs2;
                            with (obj_battlecontroller) {
                                var __hitemid = __him;
                                var __hslot = -1;
                                var __hii = 0;
                                for (__hii = 0; __hii < 12; __hii += 1) {
                                    if (tempitem[__hii][global.charturn] == __hitemid) {
                                        __hslot = __hii;
                                        break;
                                    }
                                }
                                global.chartarget[global.charturn] = real(__hp2[5]);
                                global.faceaction[global.charturn] = 3;
                                global.charaction[global.charturn] = 4;
                                global.charspecial[global.charturn] = __hitemid + 200;
                                if (__hslot >= 0) scr_itemshift_temp(__hslot, global.charturn);
                                scr_nexthero();
                            }
                        }
                    }
                }
            }
        }
    }
}

// ===== v15: FIGHT attack-bar source state (runtime/attack.txt, rewritten every frame) =====
// obj_attackpress owns the bolts.  boltspeed px/frame; close = boltframe[i] - boltx <= 0
// means the bolt has reached the press spot (x + 80).  scr_boltcheck_onebutton accepts
// -5 < close < 15 and scores 100..150 by |close|; the press is read in Draw BEFORE
// boltx += 1.  boltchar[i] = party SLOT (0=Kris,1=Susie,2=Ralsei); flag13=0 -> any
// confirm press hits the closest live bolt; flag13=1 -> button1/2/3 per slot.
if (instance_exists(obj_attackpress)) {
    var __kf = file_text_open_write("__HARNESS_ROOT__\\game_harness\\runtime\\attack.txt");
    if (__kf >= 0) {
        with (obj_attackpress) {
            file_text_write_string(__kf, "bar=" + string(x) + "," + string(y) + "," + string(boltspeed) + "," + string(boltx) + "," + string(bolttotal) + "," + string(global.flag[13]) + "," + string(active) + "," + string(timermax) + "," + string(imagetimer)); file_text_writeln(__kf);
            file_text_write_string(__kf, "have=" + string(havechar[0]) + "," + string(havechar[1]) + "," + string(havechar[2]) + "," + string(global.char[0]) + "," + string(global.char[1]) + "," + string(global.char[2])); file_text_writeln(__kf);
            file_text_write_string(__kf, "points=" + string(points[0]) + "," + string(points[1]) + "," + string(points[2])); file_text_writeln(__kf);
            var __ki = 0;
            for (__ki = 0; __ki < 3; __ki += 1) {
                if (__ki < bolttotal) {
                    file_text_write_string(__kf, "bolt=" + string(__ki) + "," + string(boltchar[__ki]) + "," + string(boltframe[__ki]) + "," + string(boltframe[__ki] - boltx) + "," + string(boltalive[__ki]) + "," + string(boltred[__ki])); file_text_writeln(__kf);
                }
            }
            file_text_write_string(__kf, "end"); file_text_writeln(__kf);
        }
        file_text_close(__kf);
    }
}
