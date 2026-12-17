package com.reaperchess.oex;

import android.app.Activity;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Build;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.util.Locale;

public class MainActivity extends Activity {

    private static final int BG_DARK      = Color.parseColor("#0B0D12");
    private static final int CARD_BG      = Color.parseColor("#141824");
    private static final int CARD_BORDER  = Color.parseColor("#252D42");
    private static final int CRIMSON      = Color.parseColor("#E11D48");
    private static final int GOLD         = Color.parseColor("#F59E0B");
    private static final int GREEN        = Color.parseColor("#10B981");
    private static final int TEXT_PRIMARY = Color.parseColor("#F8FAFC");
    private static final int TEXT_MUTED   = Color.parseColor("#94A3B8");

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private GradientDrawable roundedBox(int fillColor, int strokeColor, int strokeDp, int radiusDp) {
        GradientDrawable gd = new GradientDrawable();
        gd.setColor(fillColor);
        gd.setCornerRadius(dp(radiusDp));
        if (strokeDp > 0) {
            gd.setStroke(dp(strokeDp), strokeColor);
        }
        return gd;
    }

    private LinearLayout makeCard(LinearLayout parent) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setPadding(dp(18), dp(16), dp(18), dp(16));
        card.setBackground(roundedBox(CARD_BG, CARD_BORDER, 1, 16));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
        );
        lp.bottomMargin = dp(14);
        parent.addView(card, lp);
        return card;
    }

    private void addSectionTitle(LinearLayout parent, String title, int accentColor) {
        TextView tv = new TextView(this);
        tv.setText(title);
        tv.setTextColor(accentColor);
        tv.setTextSize(12.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setLetterSpacing(0.10f);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
        );
        lp.bottomMargin = dp(10);
        parent.addView(tv, lp);
    }

    private void addRow(LinearLayout parent, String label, String value, int valueColor) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
        );
        rlp.bottomMargin = dp(7);

        TextView left = new TextView(this);
        left.setText(label);
        left.setTextColor(TEXT_MUTED);
        left.setTextSize(13.5f);
        LinearLayout.LayoutParams llp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        row.addView(left, llp);

        TextView right = new TextView(this);
        right.setText(value);
        right.setTextColor(valueColor);
        right.setTextSize(13.5f);
        right.setTypeface(Typeface.DEFAULT_BOLD);
        right.setGravity(Gravity.END);
        row.addView(right);

        parent.addView(row, rlp);
    }

    private void addBullet(LinearLayout parent, String head, String body) {
        TextView tv = new TextView(this);
        tv.setText("•  " + head + " — " + body);
        tv.setTextColor(TEXT_PRIMARY);
        tv.setTextSize(13.5f);
        tv.setLineSpacing(dp(3), 1.0f);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
        );
        lp.bottomMargin = dp(8);
        parent.addView(tv, lp);
    }

    private boolean launchPackageIfInstalled(String pkg) {
        PackageManager pm = getPackageManager();
        Intent intent = pm.getLaunchIntentForPackage(pkg);
        if (intent != null) {
            intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
            startActivity(intent);
            return true;
        }
        return false;
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        ScrollView scroll = new ScrollView(this);
        scroll.setBackgroundColor(BG_DARK);
        scroll.setFillViewport(true);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(18), dp(28), dp(18), dp(28));
        scroll.addView(root);

        // 1. Hero Header Card
        LinearLayout hero = new LinearLayout(this);
        hero.setOrientation(LinearLayout.VERTICAL);
        hero.setPadding(dp(20), dp(22), dp(20), dp(22));
        GradientDrawable heroBg = new GradientDrawable(
                GradientDrawable.Orientation.TL_BR,
                new int[]{ Color.parseColor("#2A0E1B"), Color.parseColor("#141824") }
        );
        heroBg.setCornerRadius(dp(20));
        heroBg.setStroke(dp(1), CRIMSON);
        hero.setBackground(heroBg);
        LinearLayout.LayoutParams heroLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
        );
        heroLp.bottomMargin = dp(16);
        root.addView(hero, heroLp);

        TextView badge = new TextView(this);
        badge.setText("VERSION 2.0  •  OEX UCI ENGINE");
        badge.setTextColor(GOLD);
        badge.setTextSize(11f);
        badge.setTypeface(Typeface.DEFAULT_BOLD);
        badge.setLetterSpacing(0.12f);
        badge.setPadding(dp(10), dp(4), dp(10), dp(4));
        badge.setBackground(roundedBox(Color.parseColor("#2A2212"), GOLD, 1, 50));
        LinearLayout.LayoutParams badgeLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
        );
        badgeLp.bottomMargin = dp(12);
        hero.addView(badge, badgeLp);

        TextView title = new TextView(this);
        title.setText("REAPER 2.0");
        title.setTextColor(TEXT_PRIMARY);
        title.setTextSize(30f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setLetterSpacing(0.05f);
        hero.addView(title);

        TextView sub = new TextView(this);
        sub.setText("GM-Killer Neural Chess Engine  •  by MD Siddique Ali");
        sub.setTextColor(TEXT_MUTED);
        sub.setTextSize(13.5f);
        LinearLayout.LayoutParams subLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
        );
        subLp.topMargin = dp(4);
        hero.addView(sub, subLp);

        // 2. Live Engine & NNUE Verification Card
        File engineFile = new File(getApplicationInfo().nativeLibraryDir, "libreaper.so");
        boolean ready = engineFile.exists() && engineFile.length() > 0;
        String sizeStr = ready
                ? String.format(Locale.US, "%.2f MB (Embedded V2 NNUE)", engineFile.length() / (1024.0 * 1024.0))
                : "Binary Missing";
        String abi = (Build.SUPPORTED_ABIS != null && Build.SUPPORTED_ABIS.length > 0)
                ? Build.SUPPORTED_ABIS[0] : "unknown";

        LinearLayout statusCard = makeCard(root);
        addSectionTitle(statusCard, "ENGINE STATUS", ready ? GREEN : CRIMSON);
        addRow(statusCard, "OEX Service", ready ? "ACTIVE & READY" : "NOT FOUND", ready ? GREEN : CRIMSON);
        addRow(statusCard, "Engine Version", "2.0 GM-Killer", GOLD);
        addRow(statusCard, "Native Binary", sizeStr, TEXT_PRIMARY);
        addRow(statusCard, "Device ABI", abi + " (NEON SIMD)", TEXT_PRIMARY);
        addRow(statusCard, "Neural Brain", "RNU2 15M+ Depth-22+ Lichess", TEXT_PRIMARY);

        // 3. Architecture & Upgrades Card
        LinearLayout featCard = makeCard(root);
        addSectionTitle(featCard, "REAPER 2.0 CAPABILITIES", CRIMSON);
        addBullet(featCard, "V2 NNUE Architecture", "(4 King Buckets x 768 -> 512)x2 SCReLU + 8 Output Buckets + PSQT + Finny Cache.");
        addBullet(featCard, "Zero-Blunder Search 2.0", "QSearch TT, Fixed Repetition Detection, Dynamic Contempt & Score-Swing Time Control.");
        addBullet(featCard, "Lethal Attack Mode", "King-zone move ordering & open-file pressure scaling with Aggression (50-200).");
        addBullet(featCard, "90-Line GM & Gambit Book", "Verified sound grandmaster & razor-sharp attacking repertoire (0 invalid lines).");

        // 4. Recommended GUI Controls Card
        LinearLayout uciCard = makeCard(root);
        addSectionTitle(uciCard, "RECOMMENDED DROIDFISH / GUI SETTINGS", GOLD);
        addRow(uciCard, "UseNNUE", "ON (Auto-Embedded)", GREEN);
        addRow(uciCard, "Threads", "4 - 6 (Phone Cores)", TEXT_PRIMARY);
        addRow(uciCard, "Hash", "128 - 256 MB", TEXT_PRIMARY);
        addRow(uciCard, "Aggression", "130 (Sharp) / 160 (Killer)", CRIMSON);
        addRow(uciCard, "Contempt", "20 (Dynamic Draw Guard)", TEXT_PRIMARY);
        addRow(uciCard, "OwnBook / Variety", "ON / 80", TEXT_PRIMARY);

        // 5. Quick Launch Action Button
        Button launchBtn = new Button(this);
        launchBtn.setText("LAUNCH CHESS GUI (DROIDFISH / ACID APE)");
        launchBtn.setTextColor(TEXT_PRIMARY);
        launchBtn.setTextSize(13.5f);
        launchBtn.setTypeface(Typeface.DEFAULT_BOLD);
        launchBtn.setAllCaps(false);
        launchBtn.setPadding(dp(16), dp(14), dp(16), dp(14));
        launchBtn.setBackground(roundedBox(CRIMSON, Color.parseColor("#FB7185"), 1, 14));
        launchBtn.setOnClickListener(new View.OnClickListener() {
            @Override
            public void onClick(View v) {
                String[] guis = {
                        "org.petero.droidfish",
                        "com.acidapechess.acidapechess",
                        "com.aartbik.android.chess",
                        "com.google.android.chess"
                };
                for (String pkg : guis) {
                    if (launchPackageIfInstalled(pkg)) {
                        return;
                    }
                }
                Toast.makeText(
                        MainActivity.this,
                        "Open DroidFish, Chess for Android, or Acid Ape Chess -> Manage Engines -> Select 'Reaper 2.0 GM-Killer'",
                        Toast.LENGTH_LONG
                ).show();
            }
        });
        LinearLayout.LayoutParams btnLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
        );
        btnLp.topMargin = dp(4);
        btnLp.bottomMargin = dp(10);
        root.addView(launchBtn, btnLp);

        TextView footer = new TextView(this);
        footer.setText("Select 'Reaper 2.0 GM-Killer' inside your UCI Chess GUI to play.");
        footer.setTextColor(TEXT_MUTED);
        footer.setTextSize(12f);
        footer.setGravity(Gravity.CENTER);
        root.addView(footer);

        setContentView(scroll);
    }
}
