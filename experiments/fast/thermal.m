// Read Apple's public process thermal state. No privileged counters required.
#import <Foundation/Foundation.h>
#include <stdio.h>

int main(void) {
    @autoreleasepool {
        NSProcessInfo *info = [NSProcessInfo processInfo];
        printf("%ld %d\n", (long)info.thermalState, (int)info.lowPowerModeEnabled);
    }
    return 0;
}
