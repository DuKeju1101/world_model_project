/*
 * Native ns-3 trace generator for the GWM routing project.
 *
 * Copy or symlink this file into <ns-3-root>/scratch/uav-gwm-dataset.cc, then run:
 *
 *   ./ns3 run "scratch/uav-gwm-dataset --outDir=/tmp/gwm_ns3/seed_420 --seed=420"
 *
 * Outputs:
 *   mobility.csv   time,node,x,y,z,vx,vy,vz
 *   links.csv      time,src,dst,distance,rxPowerDbm,snrDb,pdr,delay,contention,reachable
 *   flow_stats.csv FlowMonitor end-to-end UDP flow stats
 *   aodv_summary.csv Aggregate native AODV delivery, delay, throughput, and control traffic
 */

#include "ns3/aodv-module.h"
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/flow-monitor-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/propagation-module.h"
#include "ns3/wifi-module.h"

#include <cmath>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <string>

using namespace ns3;

namespace
{

uint64_t g_aodvControlPackets = 0;
uint64_t g_aodvControlBytes = 0;

void
CountAodvControlTx(Ptr<const Packet> packet, Ptr<Ipv4> ipv4, uint32_t interface)
{
    (void)ipv4;
    (void)interface;
    Ptr<Packet> copy = packet->Copy();
    Ipv4Header ipv4Header;
    if (copy->RemoveHeader(ipv4Header) == 0 || ipv4Header.GetProtocol() != 17)
    {
        return;
    }
    UdpHeader udpHeader;
    if (copy->PeekHeader(udpHeader) > 0 && udpHeader.GetDestinationPort() == 654)
    {
        ++g_aodvControlPackets;
        g_aodvControlBytes += packet->GetSize();
    }
}

double
DbmToMw(double dbm)
{
    return std::pow(10.0, dbm / 10.0);
}

double
LogisticPdr(double snrDb, double contention, double relativeSpeed)
{
    const double margin = snrDb - 5.5 - 1.7 * contention - 0.07 * relativeSpeed;
    return std::clamp(1.0 / (1.0 + std::exp(-0.55 * margin)), 0.0, 0.995);
}

void
WriteMobility(std::ofstream* mobility, NodeContainer* nodes)
{
    const double t = Simulator::Now().GetSeconds();
    for (uint32_t i = 0; i < nodes->GetN(); ++i)
    {
        Ptr<MobilityModel> mob = nodes->Get(i)->GetObject<MobilityModel>();
        Vector p = mob->GetPosition();
        Vector v = mob->GetVelocity();
        (*mobility) << std::fixed << std::setprecision(3) << t << "," << i << "," << p.x << "," << p.y
                    << "," << p.z << "," << v.x << "," << v.y << "," << v.z << "\n";
    }
}

void
WriteLinks(std::ofstream* links,
           NodeContainer* nodes,
           Ptr<PropagationLossModel> loss,
           double txPowerDbm,
           double noiseDbm,
           double radius,
           double pdrThreshold)
{
    const double t = Simulator::Now().GetSeconds();
    const uint32_t n = nodes->GetN();
    std::vector<uint32_t> nearDegree(n, 0);
    std::vector<Vector> pos(n);
    std::vector<Vector> vel(n);
    for (uint32_t i = 0; i < n; ++i)
    {
        Ptr<MobilityModel> mob = nodes->Get(i)->GetObject<MobilityModel>();
        pos[i] = mob->GetPosition();
        vel[i] = mob->GetVelocity();
    }
    for (uint32_t i = 0; i < n; ++i)
    {
        for (uint32_t j = 0; j < n; ++j)
        {
            if (i == j)
            {
                continue;
            }
            if (CalculateDistance(pos[i], pos[j]) <= radius)
            {
                nearDegree[i]++;
            }
        }
    }

    for (uint32_t i = 0; i < n; ++i)
    {
        Ptr<MobilityModel> src = nodes->Get(i)->GetObject<MobilityModel>();
        for (uint32_t j = 0; j < n; ++j)
        {
            if (i == j)
            {
                continue;
            }
            Ptr<MobilityModel> dst = nodes->Get(j)->GetObject<MobilityModel>();
            const double distance = CalculateDistance(pos[i], pos[j]);
            const double rxPowerDbm = loss->CalcRxPower(txPowerDbm, src, dst);
            const double signalMw = DbmToMw(rxPowerDbm);
            const double noiseMw = DbmToMw(noiseDbm);
            const double contention =
                static_cast<double>(nearDegree[i] + nearDegree[j]) / std::max(1.0, 2.0 * static_cast<double>(n - 1));
            const double dvx = vel[i].x - vel[j].x;
            const double dvy = vel[i].y - vel[j].y;
            const double dvz = vel[i].z - vel[j].z;
            const double relativeSpeed = std::sqrt(dvx * dvx + dvy * dvy + dvz * dvz);
            const double interferenceMw = contention * 0.35 * signalMw;
            const double snrDb = 10.0 * std::log10(signalMw / std::max(noiseMw + interferenceMw, 1e-15));
            const double pdr = LogisticPdr(snrDb, contention, relativeSpeed);
            const double retransmits = 1.0 / std::max(pdr, 0.05);
            const double delay = std::min(0.45, 0.006 + 0.004 * retransmits + 0.018 * contention +
                                                    0.003 * std::min(distance / radius, 2.0));
            const int reachable = (pdr >= pdrThreshold && distance <= 1.45 * radius) ? 1 : 0;
            (*links) << std::fixed << std::setprecision(6) << t << "," << i << "," << j << "," << distance
                     << "," << rxPowerDbm << "," << snrDb << "," << pdr << "," << delay << ","
                     << contention << "," << reachable << "\n";
        }
    }
}

void
Sample(std::ofstream* mobility,
       std::ofstream* links,
       NodeContainer* nodes,
       Ptr<PropagationLossModel> loss,
       double txPowerDbm,
       double noiseDbm,
       double radius,
       double pdrThreshold,
       double interval,
       double stopTime)
{
    WriteMobility(mobility, nodes);
    WriteLinks(links, nodes, loss, txPowerDbm, noiseDbm, radius, pdrThreshold);
    if (Simulator::Now().GetSeconds() + interval <= stopTime)
    {
        Simulator::Schedule(Seconds(interval),
                            &Sample,
                            mobility,
                            links,
                            nodes,
                            loss,
                            txPowerDbm,
                            noiseDbm,
                            radius,
                            pdrThreshold,
                            interval,
                            stopTime);
    }
}

} // namespace

int
main(int argc, char* argv[])
{
    uint32_t seed = 420;
    uint32_t nUavs = 20;
    uint32_t nFlows = 6;
    double simTime = 620.0;
    double sampleInterval = 1.0;
    double width = 1500.0;
    double height = 1500.0;
    double altitude = 100.0;
    double speedMin = 16.0;
    double speedMax = 28.0;
    double radius = 300.0;
    double txPowerDbm = 18.0;
    double noiseDbm = -93.0;
    double pdrThreshold = 0.35;
    double packetRate = 2.5;
    uint32_t packetSize = 1024;
    std::string outDir = "gwm_ns3_trace/seed_420";

    CommandLine cmd(__FILE__);
    cmd.AddValue("seed", "RNG seed/run number", seed);
    cmd.AddValue("nUavs", "Number of UAV nodes", nUavs);
    cmd.AddValue("nFlows", "Number of UDP flows", nFlows);
    cmd.AddValue("simTime", "Simulation time in seconds", simTime);
    cmd.AddValue("sampleInterval", "CSV sampling interval in seconds", sampleInterval);
    cmd.AddValue("width", "Scenario width in meters", width);
    cmd.AddValue("height", "Scenario height in meters", height);
    cmd.AddValue("altitude", "UAV altitude in meters", altitude);
    cmd.AddValue("speedMin", "Minimum random waypoint speed", speedMin);
    cmd.AddValue("speedMax", "Maximum random waypoint speed", speedMax);
    cmd.AddValue("radius", "Nominal communication radius", radius);
    cmd.AddValue("txPowerDbm", "Wi-Fi transmit power in dBm", txPowerDbm);
    cmd.AddValue("noiseDbm", "Receiver noise floor in dBm", noiseDbm);
    cmd.AddValue("pdrThreshold", "Reachability threshold for exported adjacency", pdrThreshold);
    cmd.AddValue("packetRate", "UDP packet rate per flow", packetRate);
    cmd.AddValue("packetSize", "UDP packet size in bytes", packetSize);
    cmd.AddValue("outDir", "Output directory", outDir);
    cmd.Parse(argc, argv);

    SeedManager::SetSeed(seed);
    SeedManager::SetRun(seed);
    std::filesystem::create_directories(outDir);

    NodeContainer nodes;
    nodes.Create(nUavs);

    Ptr<RandomBoxPositionAllocator> allocator = CreateObject<RandomBoxPositionAllocator>();
    allocator->SetAttribute("X", StringValue("ns3::UniformRandomVariable[Min=0.0|Max=" + std::to_string(width) + "]"));
    allocator->SetAttribute("Y", StringValue("ns3::UniformRandomVariable[Min=0.0|Max=" + std::to_string(height) + "]"));
    allocator->SetAttribute("Z", StringValue("ns3::ConstantRandomVariable[Constant=" + std::to_string(altitude) + "]"));

    MobilityHelper mobility;
    mobility.SetPositionAllocator(allocator);
    mobility.SetMobilityModel("ns3::RandomWaypointMobilityModel",
                              "Speed",
                              StringValue("ns3::UniformRandomVariable[Min=" + std::to_string(speedMin) +
                                          "|Max=" + std::to_string(speedMax) + "]"),
                              "Pause",
                              StringValue("ns3::ConstantRandomVariable[Constant=0.0]"),
                              "PositionAllocator",
                              PointerValue(allocator));
    mobility.Install(nodes);

    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211b);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                 "DataMode",
                                 StringValue("DsssRate11Mbps"),
                                 "ControlMode",
                                 StringValue("DsssRate1Mbps"));
    YansWifiChannelHelper channel;
    channel.SetPropagationDelay("ns3::ConstantSpeedPropagationDelayModel");
    channel.AddPropagationLoss("ns3::LogDistancePropagationLossModel",
                               "Exponent",
                               DoubleValue(2.35),
                               "ReferenceDistance",
                               DoubleValue(1.0),
                               "ReferenceLoss",
                               DoubleValue(46.67));
    channel.AddPropagationLoss("ns3::NakagamiPropagationLossModel");
    YansWifiPhyHelper phy;
    phy.SetChannel(channel.Create());
    phy.Set("TxPowerStart", DoubleValue(txPowerDbm));
    phy.Set("TxPowerEnd", DoubleValue(txPowerDbm));
    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac");
    NetDeviceContainer devices = wifi.Install(phy, mac, nodes);

    InternetStackHelper internet;
    AodvHelper aodv;
    internet.SetRoutingHelper(aodv);
    internet.Install(nodes);
    Ipv4AddressHelper ipv4;
    ipv4.SetBase("10.1.0.0", "255.255.0.0");
    Ipv4InterfaceContainer interfaces = ipv4.Assign(devices);

    for (uint32_t f = 0; f < nFlows; ++f)
    {
        uint32_t src = f % nUavs;
        uint32_t dst = (src + 7 + 3 * f) % nUavs;
        if (dst == src)
        {
            dst = (dst + 1) % nUavs;
        }
        uint16_t port = static_cast<uint16_t>(9000 + f);
        OnOffHelper onoff("ns3::UdpSocketFactory", InetSocketAddress(interfaces.GetAddress(dst), port));
        onoff.SetConstantRate(DataRate(static_cast<uint64_t>(packetRate * packetSize * 8)), packetSize);
        onoff.SetAttribute("StartTime", TimeValue(Seconds(5.0 + f * 0.1)));
        onoff.SetAttribute("StopTime", TimeValue(Seconds(simTime - 1.0)));
        onoff.Install(nodes.Get(src));

        PacketSinkHelper sink("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), port));
        ApplicationContainer sinkApp = sink.Install(nodes.Get(dst));
        sinkApp.Start(Seconds(0.0));
        sinkApp.Stop(Seconds(simTime));
    }

    Ptr<LogDistancePropagationLossModel> logLoss = CreateObject<LogDistancePropagationLossModel>();
    logLoss->SetAttribute("Exponent", DoubleValue(2.35));
    logLoss->SetAttribute("ReferenceDistance", DoubleValue(1.0));
    logLoss->SetAttribute("ReferenceLoss", DoubleValue(46.67));
    Ptr<NakagamiPropagationLossModel> fading = CreateObject<NakagamiPropagationLossModel>();
    fading->SetNext(logLoss);

    FlowMonitorHelper flowmon;
    Ptr<FlowMonitor> monitor = flowmon.InstallAll();
    Config::ConnectWithoutContext("/NodeList/*/$ns3::Ipv4L3Protocol/Tx",
                                  MakeCallback(&CountAodvControlTx));

    std::ofstream mobilityCsv(outDir + "/mobility.csv");
    std::ofstream linksCsv(outDir + "/links.csv");
    mobilityCsv << "time,node,x,y,z,vx,vy,vz\n";
    linksCsv << "time,src,dst,distance,rxPowerDbm,snrDb,pdr,delay,contention,reachable\n";
    Simulator::Schedule(Seconds(0.0),
                        &Sample,
                        &mobilityCsv,
                        &linksCsv,
                        &nodes,
                        fading,
                        txPowerDbm,
                        noiseDbm,
                        radius,
                        pdrThreshold,
                        sampleInterval,
                        simTime);

    Simulator::Stop(Seconds(simTime));
    Simulator::Run();

    monitor->CheckForLostPackets();
    Ptr<Ipv4FlowClassifier> classifier = DynamicCast<Ipv4FlowClassifier>(flowmon.GetClassifier());
    std::ofstream flowCsv(outDir + "/flow_stats.csv");
    flowCsv << "flowId,source,destination,sourcePort,destinationPort,protocol,isApplication,"
               "txPackets,rxPackets,lostPackets,delaySum,throughputKbps\n";
    uint64_t applicationTxPackets = 0;
    uint64_t applicationRxPackets = 0;
    uint64_t applicationRxBytes = 0;
    double applicationDelaySum = 0.0;
    for (const auto& item : monitor->GetFlowStats())
    {
        Ipv4FlowClassifier::FiveTuple tuple = classifier->FindFlow(item.first);
        const FlowMonitor::FlowStats& stats = item.second;
        const bool isApplication = tuple.protocol == 17 && tuple.destinationPort >= 9000 &&
                                   tuple.destinationPort < 9000 + nFlows;
        const double throughputKbps =
            stats.rxBytes * 8.0 / std::max(1.0, simTime - 5.0) / 1000.0;
        flowCsv << item.first << "," << tuple.sourceAddress << "," << tuple.destinationAddress << ","
                << tuple.sourcePort << "," << tuple.destinationPort << "," << unsigned(tuple.protocol) << ","
                << (isApplication ? 1 : 0) << "," << stats.txPackets << "," << stats.rxPackets << ","
                << stats.lostPackets << "," << stats.delaySum.GetSeconds() << "," << throughputKbps << "\n";
        if (isApplication)
        {
            applicationTxPackets += stats.txPackets;
            applicationRxPackets += stats.rxPackets;
            applicationRxBytes += stats.rxBytes;
            applicationDelaySum += stats.delaySum.GetSeconds();
        }
    }
    const uint64_t applicationLostPackets = applicationTxPackets - applicationRxPackets;
    const double applicationPdr = static_cast<double>(applicationRxPackets) /
                                  std::max<uint64_t>(applicationTxPackets, 1);
    const double applicationAvgDelay = applicationDelaySum /
                                       std::max<uint64_t>(applicationRxPackets, 1);
    const double applicationThroughputKbps = applicationRxBytes * 8.0 /
                                             std::max(1.0, simTime - 5.0) / 1000.0;
    std::ofstream aodvCsv(outDir + "/aodv_summary.csv");
    aodvCsv << "seed,nUavs,nFlows,simTime,txPackets,rxPackets,lostPackets,pdr,avgDelay,"
               "throughputKbps,controlPackets,controlBytes\n";
    aodvCsv << seed << "," << nUavs << "," << nFlows << "," << simTime << ","
            << applicationTxPackets << "," << applicationRxPackets << ","
            << applicationLostPackets << "," << applicationPdr << ","
            << applicationAvgDelay << "," << applicationThroughputKbps << ","
            << g_aodvControlPackets << "," << g_aodvControlBytes << "\n";
    Simulator::Destroy();
    return 0;
}
