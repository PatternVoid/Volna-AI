// Read-only system counters. Output one energy delta per newline on stdin.
#import <Foundation/Foundation.h>
#include <stdio.h>
extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef,CFStringRef,uint64_t,uint64_t,uint64_t);
extern CFTypeRef IOReportCreateSubscription(CFAllocatorRef,CFMutableDictionaryRef,CFMutableDictionaryRef*,uint64_t,CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(CFTypeRef,CFMutableDictionaryRef,CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef,CFDictionaryRef,CFTypeRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef,int32_t);

int main(void) {
    @autoreleasepool {
        CFDictionaryRef src=IOReportCopyChannelsInGroup(CFSTR("Energy Model"),NULL,0,0,0);
        if (!src) return 2;
        CFMutableDictionaryRef channels=CFDictionaryCreateMutableCopy(NULL,0,src);
        CFRelease(src);
        CFMutableDictionaryRef result=NULL;
        CFTypeRef sub=IOReportCreateSubscription(NULL,channels,&result,0,NULL);
        if (!sub || !result) return 3;
        CFDictionaryRef prev=IOReportCreateSamples(sub,channels,NULL);
        if (!prev) return 4;
        double then=NSProcessInfo.processInfo.systemUptime;
        puts("ready");fflush(stdout);
        while (getchar()=='\n') @autoreleasepool {
            CFDictionaryRef cur=IOReportCreateSamples(sub,channels,NULL);
            double now=NSProcessInfo.processInfo.systemUptime;
            if (!cur) return 5;
            NSDictionary *delta=CFBridgingRelease(IOReportCreateSamplesDelta(prev,cur,NULL));
            CFRelease(prev);
            prev=cur;
            NSNumber *nanojoules=nil;
            for (NSDictionary *row in delta[@"IOReportChannels"]) {
                CFDictionaryRef ch=(__bridge CFDictionaryRef)row;
                NSString *name=(__bridge NSString *)IOReportChannelGetChannelName(ch);
                NSString *unit=(__bridge NSString *)IOReportChannelGetUnitLabel(ch);
                if ([name isEqualToString:@"GPU Energy"]) {
                    if (nanojoules || ![unit isEqualToString:@"nJ"]) return 7;
                    nanojoules=@(IOReportSimpleGetIntegerValue(ch,0));
                }
            }
            if (!nanojoules || nanojoules.longLongValue<0) return 8;
            NSData *json=[NSJSONSerialization dataWithJSONObject:@{@"seconds":@(now-then),@"gpu_nj":nanojoules}
                     options:0 error:nil];
            if (!json) return 6;
            fwrite(json.bytes,1,json.length,stdout);
            putchar('\n');fflush(stdout);
            then=now;
        }
        CFRelease(prev);CFRelease(channels);CFRelease(result);CFRelease(sub);
    }
}
