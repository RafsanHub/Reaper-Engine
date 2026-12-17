#if defined(REAPER_EMBEDDED_INCBIN) && defined(REAPER_NET_PATH)
#include <cstdint>

#define REAPER_STR_HELPER(x) #x
#define REAPER_STR(x) REAPER_STR_HELPER(x)

#if defined(__APPLE__)
__asm__(
    ".section __CONST,__const\n"
    ".balign 64\n"
    ".global _reaper_embedded_net_start\n"
    "_reaper_embedded_net_start:\n"
    ".incbin \"" REAPER_STR(REAPER_NET_PATH) "\"\n"
    ".global _reaper_embedded_net_end\n"
    "_reaper_embedded_net_end:\n"
    ".previous\n"
);
#else
__asm__(
    ".section .rodata\n"
    ".balign 64\n"
    ".global reaper_embedded_net_start\n"
    "reaper_embedded_net_start:\n"
    ".incbin \"" REAPER_STR(REAPER_NET_PATH) "\"\n"
    ".global reaper_embedded_net_end\n"
    "reaper_embedded_net_end:\n"
    ".previous\n"
);
#endif
#endif
