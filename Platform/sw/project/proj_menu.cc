#include "proj_menu.h"

#include <stdio.h>

#include "menu.h"
#include "npu_fc.h"
#include "platform_test.h"

extern uint32_t g_tflm_max_samples;   // defined in app/tflm_runner.cc
extern uint32_t g_arena_off;

namespace {

#if AAML_NPU_VERIFY
void vm_show() { printf("verify mask = 0x%02x\n", (unsigned)g_aaml_vmask); }
void vm_none() { g_aaml_vmask = 0; vm_show(); }
void vm_all() { g_aaml_vmask = 0x3F; vm_show(); }
void vm_bmm() { g_aaml_vmask ^= 1u << 0; vm_show(); }
void vm_add() { g_aaml_vmask ^= 1u << 1; vm_show(); }
void vm_mul() { g_aaml_vmask ^= 1u << 2; vm_show(); }
void vm_sub() { g_aaml_vmask ^= 1u << 3; vm_show(); }
void vm_sqd() { g_aaml_vmask ^= 1u << 4; vm_show(); }
void vm_sum() { g_aaml_vmask ^= 1u << 5; vm_show(); }
void vm_fc() { g_aaml_vmask ^= 1u << 6; vm_show(); }
#endif
void arena_next() {
  static const uint32_t offs[] = {0x000, 0x3E0, 0xE40, 0x400, 0x020, 0x800, 0xFE0};
  static unsigned i = 0;
  i = (i + 1) % (sizeof(offs) / sizeof(offs[0]));
  g_arena_off = offs[i];
  printf("arena offset = 0x%03x\n", (unsigned)g_arena_off);
}
void fence_toggle() {
  g_npu_use_fence ^= 1u;
  printf("fence.i before NPU launch: %s\n", g_npu_use_fence ? "on" : "off");
}
void samples_toggle() {
  g_tflm_max_samples = g_tflm_max_samples ? 0 : 1;
  printf("TFLM samples: %s\n", g_tflm_max_samples ? "1" : "all");
}

const MenuItem kLabItems[] = {
    MENU_ITEM('a', "Basic platform tests", platform_test),
    MENU_ITEM('n', "TFLM: toggle 1 sample / all samples", samples_toggle),
    MENU_ITEM('o', "TFLM: next arena offset", arena_next),
    MENU_ITEM('e', "NPU: toggle fence.i before launch", fence_toggle),
#if AAML_NPU_VERIFY
    MENU_ITEM('0', "NPU verify: none", vm_none),
    MENU_ITEM('1', "NPU verify: all but FC", vm_all),
    MENU_ITEM('b', "NPU verify: toggle BMM", vm_bmm),
    MENU_ITEM('d', "NPU verify: toggle ADD", vm_add),
    MENU_ITEM('m', "NPU verify: toggle MUL", vm_mul),
    MENU_ITEM('s', "NPU verify: toggle SUB", vm_sub),
    MENU_ITEM('q', "NPU verify: toggle SQDIFF", vm_sqd),
    MENU_ITEM('r', "NPU verify: toggle ROWSUM", vm_sum),
    MENU_ITEM('f', "NPU verify: toggle FC", vm_fc),
#endif
    MENU_END,
};

const Menu kLabMenu = {
    "Lab 0: Basic Platform Tests",
    "lab0",
    kLabItems,
};

}  // namespace

void lab_menu_run(void) { menu_run(&kLabMenu); }
