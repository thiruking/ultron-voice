# Put the default microphone at full input level and take it off mute.
#
# Windows keeps a per-device capture level (the old Control Panel "Microphone
# level" slider) that is independent of the output volume. It was found at 28%
# on this PC: Whisper then received -49 dBFS noise, transcribed it as "All
# right." / "Playtone", and the wake word never landed. Run by the desktop app
# at startup; safe to run by hand.
$src = @'
using System;
using System.Runtime.InteropServices;

public static class UltronMic {
    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumeratorComObject { }

    [ComImport, Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDeviceEnumerator {
        int EnumAudioEndpoints(int dataFlow, int stateMask, IntPtr devices);
        int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice device);
        int GetDevice(string id, out IMMDevice device);
    }

    [ComImport, Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IMMDevice {
        int Activate(ref Guid iid, int clsCtx, IntPtr activationParams, [MarshalAs(UnmanagedType.IUnknown)] out object iface);
        int OpenPropertyStore(int access, IntPtr store);
        int GetId([MarshalAs(UnmanagedType.LPWStr)] out string id);
        int GetState(out int state);
    }

    [ComImport, Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    interface IAudioEndpointVolume {
        int RegisterControlChangeNotify(IntPtr n);
        int UnregisterControlChangeNotify(IntPtr n);
        int GetChannelCount(out int count);
        int SetMasterVolumeLevel(float level, Guid ctx);
        int SetMasterVolumeLevelScalar(float level, Guid ctx);
        int GetMasterVolumeLevel(out float level);
        int GetMasterVolumeLevelScalar(out float level);
        int SetChannelVolumeLevel(int ch, float level, Guid ctx);
        int SetChannelVolumeLevelScalar(int ch, float level, Guid ctx);
        int GetChannelVolumeLevel(int ch, out float level);
        int GetChannelVolumeLevelScalar(int ch, out float level);
        int SetMute(int mute, Guid ctx);
        int GetMute(out int mute);
    }

    static IAudioEndpointVolume Capture() {
        var en = (IMMDeviceEnumerator)new MMDeviceEnumeratorComObject();
        IMMDevice dev;
        en.GetDefaultAudioEndpoint(1, 0, out dev);
        Guid iid = new Guid("5CDF2C82-841E-4546-9722-0CF74078229A");
        object o;
        dev.Activate(ref iid, 1, IntPtr.Zero, out o);
        return (IAudioEndpointVolume)o;
    }

    public static string Fix() {
        var v = Capture();
        Guid ctx = Guid.Empty;
        float before; int wasMuted;
        v.GetMasterVolumeLevelScalar(out before);
        v.GetMute(out wasMuted);
        v.SetMute(0, ctx);
        v.SetMasterVolumeLevelScalar(1.0f, ctx);
        float after; int muted;
        v.GetMasterVolumeLevelScalar(out after);
        v.GetMute(out muted);
        return "mic level " + Math.Round(before * 100) + "%" + (wasMuted != 0 ? " (muted)" : "")
            + " -> " + Math.Round(after * 100) + "%" + (muted != 0 ? " (muted)" : "");
    }
}
'@
try {
    Add-Type -TypeDefinition $src -Language CSharp -ErrorAction Stop
    [UltronMic]::Fix()
} catch {
    Write-Output ("mic level fix skipped: " + $_.Exception.Message)
}
