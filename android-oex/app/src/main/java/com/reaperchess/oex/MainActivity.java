package com.reaperchess.oex;

import android.app.Activity;
import android.os.Bundle;
import android.widget.TextView;

public class MainActivity extends Activity {
    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        TextView tv = new TextView(this);
        tv.setPadding(48, 80, 48, 48);
        tv.setTextSize(17f);
        tv.setText("Reaper 1.0.0 OEX Ready!\n\n"
                 + "Open DroidFish, Chess for Android, or Acid Ape Chess\n"
                 + "and select 'Reaper 1.0.0' from the UCI Engine list.\n\n"
                 + "Custom UCI Controls:\n"
                 + "- Hash (1 - 4096 MB)\n"
                 + "- Threads (1 - 64 Cores)\n"
                 + "- Aggression (50 - 200)\n"
                 + "- Contempt (-100 - 100)\n"
                 + "- MultiPV (1 - 10)");
        setContentView(tv);
    }
}
