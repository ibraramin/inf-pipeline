# Home Networking Essentials

A home network is a handful of concepts repeated: an router assigns addresses, radios carry traffic through walls, and cables beat both for reliability. Most home Wi-Fi misery traces back to one router in a far corner, a password shared with every gadget ever owned, and firmware last updated when the router was unboxed. Fix placement first, firmware second, and exotic settings last. The router is also your firewall, so how you configure it decides what the outside world can reach.

## Router Placement

Place the router centrally, elevated, and away from metal filing cabinets, aquariums, and thick concrete. Wi-Fi radiates outward and downward, so a corner-mounted router wastes half its coverage outside the house. Keep it at least a metre from microwaves and baby monitors, which shout on the same 2.4 gigahertz band. For a two-storey house, a central upstairs location often covers better than the ground-floor hallway where the incoming cable happens to land. If dead zones persist after repositioning, add a wired access point or a mesh node before assuming you need a more powerful router — transmit power is usually capped by law anyway.

## 2.4 GHz vs 5 GHz

The 2.4 gigahertz band travels farther and penetrates walls better, but it has only three non-overlapping channels (1, 6, and 11) and it collides with neighbours, Bluetooth, and microwaves. The 5 gigahertz band is faster and far less crowded, but its signal dies sooner through brick and plaster. A sensible split: put stationary devices, smart plugs, and anything two rooms away on 2.4 gigahertz, and laptops and phones near the router on 5 gigahertz. Dual-band routers that steer one network name between bands can strand older devices on the slow band, so a separate SSID for 2.4 gigahertz remains a pragmatic choice.

## Passwords and WPA3

Use WPA3 where every device supports it, or WPA2-AES as the fallback; never use WEP or TKIP, both of which are broken. A passphrase of four or more random words beats a clever eight-character password because length defeats brute force better than symbol sprinkling. Change the router administrator password from the factory default — "admin/admin" is the first thing scanners try. Disable WPS: its PIN mode has a known design flaw that lets attackers recover the passphrase in hours. Unique guest network settings should isolate guests from your local devices, which matters when visitors run arbitrary apps on your network.

## Ethernet and Cabling

A Cat6 cable reliably delivers gigabit speeds to 100 metres, while Cat5e handles gigabit to about 55 metres in practice. Run cables to fixed devices: desktops, televisions, game consoles, and any office desk. Buried or wall-run cable should be solid-core; patch leads between devices can be stranded. Avoid running network cable tight against mains wiring for long distances, and keep it away from fluorescent ballasts. A 30-metre Cat6 run to a garden office costs little and outperforms any repeater. Powerline adapters over old house wiring are a last resort and rarely exceed 100 megabits in real use.

## DHCP and Static Leases

The router's DHCP server hands out addresses automatically, typically from a pool like 192.168.1.100 to 192.168.1.199 for a lease of 24 hours. Give servers, network printers, and home-automation hubs static DHCP leases — reservations tied to their MAC addresses — so their addresses never change and port forwards keep working. Reserving outside the dynamic pool is cleaner, but either way, write the assignments down. If a device cannot get an address, check whether the pool is exhausted before blaming the device; a pool of 100 leases struggles when a smart home adds 80 bulbs, plugs, and sensors.

## Troubleshooting Slow Wi-Fi

Diagnose in layers. First test wired: plug a laptop into the router with Ethernet and run a speed test. If wired is slow, the problem is the broadband line or router, not Wi-Fi. If wired is fast but Wi-Fi is slow, stand two metres from the router and retest; then move to the problem room. Check which band and channel you are on, and count neighbours sharing your channel. Rebooting helps more often than any setting: a router up for two years accumulates dead connections and memory leaks. Finally, update firmware — vendors patch both security holes and throughput bugs, and one router in this household doubled its 2.4 gigahertz range after a firmware update.
