using System;
using System.Linq;
var room = Data.Rooms.FirstOrDefault(r => r.Name.Content == "room_dark7");
Console.WriteLine($"ROOM room_dark7 ({room.Width}x{room.Height})");
foreach (var obj in room.GameObjects)
{
    string n = obj.ObjectDefinition?.Name?.Content ?? "?";
    float w = n.Contains("solid") ? 40f * obj.ScaleX : (n.Contains("slide") ? 20f * obj.ScaleX : 40f * obj.ScaleX);
    float h = n.Contains("solid") ? 40f * obj.ScaleY : (n.Contains("slide") ? 20f * obj.ScaleY : 40f * obj.ScaleY);
    if (obj.X + w >= 400 && obj.X <= 520 && obj.Y + h >= 350 && obj.Y <= 480)
        Console.WriteLine($"  {n} rect=({obj.X}..{obj.X+w}, {obj.Y}..{obj.Y+h}) scale=({obj.ScaleX},{obj.ScaleY})");
}
