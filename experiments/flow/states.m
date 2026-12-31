// Optional read-only GPU performance-state residency sampling.
// Preserve the device's original state names. Do not infer MHz from their indices.
#import <Foundation/Foundation.h>
#include <unistd.h>
#include <string.h>
extern CFDictionaryRef IOReportCopyChannelsInGroup(CFStringRef,CFStringRef,uint64_t,uint64_t,uint64_t);
extern CFTypeRef IOReportCreateSubscription(CFAllocatorRef,CFMutableDictionaryRef,CFMutableDictionaryRef*,uint64_t,CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(CFTypeRef,CFMutableDictionaryRef,CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef,CFDictionaryRef,CFTypeRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern int IOReportStateGetCount(CFDictionaryRef);
extern CFStringRef IOReportStateGetNameForIndex(CFDictionaryRef,int);
extern uint64_t IOReportStateGetResidency(CFDictionaryRef,int);

int main(int argc, char **argv) {
    @autoreleasepool {
        CFDictionaryRef src=IOReportCopyChannelsInGroup(CFSTR("GPU Stats"),CFSTR("GPU Performance States"),0,0,0);
        if (!src) return 2;
        CFMutableDictionaryRef channels=CFDictionaryCreateMutableCopy(NULL,0,src);
        CFRelease(src);
        CFMutableDictionaryRef result=NULL;
        CFTypeRef sub=IOReportCreateSubscription(NULL,channels,&result,0,NULL);
        if (!sub || !result) return 3;
        CFDictionaryRef prev=IOReportCreateSamples(sub,channels,NULL);
        if (!prev) return 4;
        int times=argc>1?atoi(argv[1]):1;
        bool reportMax=argc==3 && !strcmp(argv[2],"--top");
        for(int i=0;i<times;++i) @autoreleasepool {
            usleep(250000);
            CFDictionaryRef cur=IOReportCreateSamples(sub,channels,NULL);
            if (!cur) return 5;
            NSDictionary *delta=CFBridgingRelease(IOReportCreateSamplesDelta(prev,cur,NULL));
            CFRelease(prev);
            prev=cur;
            NSMutableDictionary *output=[NSMutableDictionary dictionary];
            output[@"time"]=@([NSProcessInfo processInfo].systemUptime);
            for (NSDictionary *row in delta[@"IOReportChannels"]) {
                CFDictionaryRef ch=(__bridge CFDictionaryRef)row;
                NSString *name=(__bridge NSString *)IOReportChannelGetChannelName(ch);
                if(!name) continue;
                NSMutableDictionary *state=[NSMutableDictionary dictionary];
                int highest=-1;
                for(int n=0;n<IOReportStateGetCount(ch);n++) {
                    NSString *key=(__bridge NSString *)IOReportStateGetNameForIndex(ch,n);
                    uint64_t ticks=IOReportStateGetResidency(ch,n);
                    if(key && ticks) state[key]=@(ticks);
                    if(reportMax && [key hasPrefix:@"P"]) {
                        int index=[[key substringFromIndex:1] intValue];
                        if(index>highest && [key isEqualToString:[NSString stringWithFormat:@"P%d",index]])
                            highest=index;
                    }
                }
                output[name]=state;
                if(reportMax && [name isEqualToString:@"GPUPH"] && highest>=0) output[@"top"]=@(highest);
            }
            NSData *json=[NSJSONSerialization dataWithJSONObject:output options:0 error:nil];
            if(!json) return 6;
            fwrite(json.bytes,1,json.length,stdout);
            putchar('\n');fflush(stdout);
        }
        CFRelease(prev);CFRelease(channels);CFRelease(result);CFRelease(sub);
    }
}
