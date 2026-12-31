// Read-only local telemetry. No SMC setters or fan controls. Sensor keys on
// Apple silicon vary, so retain their names and filter invalid channels.
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <math.h>
#include <stdint.h>

typedef struct {
    uint32_t key;
    uint8_t version[6];
    struct {uint16_t version, length; uint32_t cpu, gpu, mem;} limit;
    struct {uint32_t size, type; uint8_t attrs;} info;
    uint8_t result, status, command;
    uint32_t index;
    uint8_t bytes[32];
} Packet;

_Static_assert(sizeof(Packet) == 80, "SMC message layout");
static io_connect_t smc;
static uint32_t code(const char *s) {
    return ((uint32_t)s[0]<<24) | ((uint32_t)s[1]<<16) | ((uint32_t)s[2]<<8) | s[3];
}

static bool readPacket(Packet p, Packet *out) {
    size_t size=sizeof *out;
    return IOConnectCallStructMethod(smc, 2, &p, sizeof p, out, &size) == KERN_SUCCESS
        && size == sizeof *out && out->result == 0;
}

static float readNumber(const char *name) {
    Packet request = {.key=code(name), .command=9}, answer={0};
    if (!readPacket(request, &answer) || answer.info.size != 4 || answer.info.type != code("flt ")) return NAN;
    request.info.size = 4;
    request.command = 5;
    if (!readPacket(request, &answer)) return NAN;
    float x;
    memcpy(&x, answer.bytes, 4);
    return x;
}

static io_service_t service(const char *name) {
    return IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching(name));
}

static void collect(NSMutableDictionary *out, const char *name) {
    float x=readNumber(name);
    if (isfinite(x) && (name[0]=='F' ? (x>=0 && x<12000) : (x>=12 && x<125)))
        out[@(name)] = @(round(x*10)/10.);
}

int main(int argc, const char **argv) {
    @autoreleasepool {
        io_service_t controller=service("AppleSMC");
        if (!controller || IOServiceOpen(controller, mach_task_self(), 0, &smc)!=KERN_SUCCESS) return 2;
        IOObjectRelease(controller);
        NSMutableDictionary *values=[NSMutableDictionary dictionary];
        // Only read temperature and current fan RPM. An explicit list limits
        // subsequent samples to the available channels.
        if (argc==2 && !strcmp(argv[1],"--gpu")) {
            // Include the additional GPU sensor banks on other M-series chips.
            for (const char *bank="0123"; *bank; ++bank)
                for (const char *i="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"; *i; ++i) {
                    const char name[]={'T','g',*bank,*i,0};
                    collect(values,name);
                }
            collect(values,"F0Ac");
            collect(values,"F1Ac");
        } else if (argc==1) {
            for (const char *k="gp"; *k; ++k)
                for (const char *i="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"; *i; ++i) {
                    const char name[]={'T',*k,'0',*i,0};
                    collect(values,name);
                }
            collect(values,"F0Ac");
            collect(values,"F1Ac");
        } else {
            for (int i=1; i<argc; ++i) {
                const char *k=argv[i];
                if (strlen(k)!=4 || (strncmp(k,"Tg0",3) && strncmp(k,"Tp0",3) &&
                                      strcmp(k,"F0Ac") && strcmp(k,"F1Ac"))) return 3;
                collect(values,k);
            }
        }
        IOServiceClose(smc);
        NSProcessInfo *p = NSProcessInfo.processInfo;
        NSMutableDictionary *row=[@{@"sensors":values, @"state":@(p.thermalState), @"low":@(p.lowPowerModeEnabled)} mutableCopy];
        double load;
        if (getloadavg(&load,1)==1) row[@"load1"]=@(round(load*100)/100.);
        io_service_t agx=service("AGXAccelerator");
        if (agx) {
            NSDictionary *perf=CFBridgingRelease(IORegistryEntryCreateCFProperty(agx,CFSTR("PerformanceStatistics"),NULL,0));
            if (perf[@"Device Utilization %"]) row[@"gpu_busy"]=perf[@"Device Utilization %"];
            IOObjectRelease(agx);
        }
        NSData *json=[NSJSONSerialization dataWithJSONObject:row options:NSJSONWritingSortedKeys error:nil];
        if (!json) return 4;
        fwrite(json.bytes,1,json.length,stdout);
        putchar('\n');
    }
    return 0;
}
