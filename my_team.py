"""Structured move policy. No opponent imports, rollouts, route extraction or search at decision time."""
from collections import deque
import random
import numpy as np
from contest.game import Agent

# Neutral log-parameters are a domain-informed starting point, not trained weights.
PARAMS = {'object': [-0.022424344862035674, 3.680848242225225, -13.00566381394016, 5.5608922251887245, 4.648561785907591, 1.3849065020394207, 2.1888862915327474, 0.5426256868077196, -1.3168519058782286, -1.6096776937211754, -2.891354999987005, -1.880582707897283, 2.500456417699423, 1.501749846596636, -0.4222073385474922, -17.343203819455255, 0.5837335892452327, 3.2160203903451268, 2.921083220726626, 26.286372019261275, 64.99904801364337, -2.332273297778028, 0.7138672646245416, -1.2610447563149738, -4.339375020233946, -1.4890218649510574, -3.857986406420134, 0.24576056029442064, -4.101539058683145, -0.45399615721515646, -33.536101016752525, -10.333797915270729, -31.76507079496241, 0.0, 0.0, 0.0, -0.0010776970450917583, -0.011605340213703906, -0.015380680590746175, -0.0010388268591426772, 0.048944683220871685, -1.411301681497136], 'edge': [-0.9999488926442263, -1.264994667175335], 'move': [17.277011096308687, -30.15811732462315, -10.158523604290787, -1.5872690090671007, -0.4126897282898623, -0.8547088363275395, -0.2519548451685884, -0.09448305838264517, -0.897866674721646, 1.4971330633389512, 1.4641495973808212, -1.0531900100717169e-07, 3.6547766052580486e-08], 'groups': [[-0.008560668024406352, -0.027740211926475328, 0.05999705578106914, -0.06710409119848743, 0.11369105625927416, -0.020578173015856967, -0.03872269501225593, 0.0560686606090419, 0.04402779376995585, -0.0783009944608501, -0.04828665329554616, -0.03350746225242009], [0.20237450430648563, 0.007118222663834315, 0.0977440453027786, 0.04595299416415275, -0.026874331053949607, -0.011521963908517585, -0.0066912042868051795, -0.03380337319597592, -0.06432944533327216, -0.010961324687333044, 0.02920911456490438, -0.039388672254430095], [0.12216076469105587, -0.07831322058701362, 0.010610267611104831, -0.002362245230356552, 0.08893904299272803, 0.042251339267848735, 0.14848446202991714, -0.051481842420268764, 0.03212477174736688, -0.030150243030827598, 0.08675242421003336, -0.11458283271625952], [0.0811708274391486, -0.07378811166869, 0.020780286490792634, -0.014529433867719203, 0.05786921331598954, 0.06046187821517002, -0.001960013322493849, 0.08731401305751534, 0.033376910770740835, 0.054345244636586375, -0.033369795811317944, -0.04023007910648349], [0.09673189292025815, 0.08874027503642216, -0.12346207612355746, 0.09527956665220372, -0.004848629046594395, -0.11652142823102946, -0.09261430678522632, -0.03789617140450042, 0.054037571879179624, 0.11493183702363872, -0.017019221708352187, 0.07203037326999291], [0.06258927924706964, 0.029132256808474127, -0.03169957876526713, 0.00919086783663134, 0.0637825548179378, 0.18787233668787495, 0.0845686327650097, 0.015219503758693805, 0.012298283901626772, 0.11818391981594757, -0.03836294010623339, 0.022311342955610807], [0.08577281647490621, 0.08632278938522397, 0.009550200670559382, 0.007763410293460075, -0.12363874903732774, -0.15500883545545713, 0.0375200626703848, -0.012907665817552557, -0.14509549257334417, -0.005811833716439612, 0.001937656930377966, 0.08231875563538481]]}
NAMES=('East','West','North','South','Stop')
DELTAS=((1,0),(-1,0),(0,1),(0,-1),(0,0))
def clip(x,a,b):return max(a,min(b,x))

class Geometry:
    def __init__(self,s,red):
        w=s.get_walls();self.xy=sorted(w.as_list(False));n=len(self.xy)
        self.idx=idx={p:i for i,p in enumerate(self.xy)}
        self.moves=nb=np.array([[idx.get((x+a,y+b),i) for a,b in DELTAS] for i,(x,y) in enumerate(self.xy)])
        self.xyarr=np.asarray(self.xy);self.home=(self.xyarr[:,0]<w.width//2)==red
        self.gates=np.array([i for i,(x,y) in enumerate(self.xy) if x==w.width//2-int(red)
                             and (x+(1 if red else -1),y) in idx])
        eg=0 if red else 1
        self.otherg=nb[self.gates,eg]
        self.dist=d=np.full((n,n),999,dtype=np.int16)
        adj=[set(map(int,ns))-{i} for i,ns in enumerate(nb)]
        for i in range(n):
            q=deque([i]);row=d[i];row[i]=0
            while q:
                a=q.popleft();nxt=int(row[a])+1
                for b in adj[a]:
                    if row[b]==999:row[b]=nxt;q.append(b)
        # Peel cul-de-sacs. This encodes shared exits without computing a move to them.
        deg=list(map(len,adj));q=deque(i for i,x in enumerate(deg) if x==1);removed=[]
        while q:
            i=q.popleft()
            others=[j for j in adj[i] if deg[j]>0]
            if not others:continue
            j=others[0];removed.append((i,j));deg[i]=0;deg[j]-=1
            if deg[j]==1:q.append(j)
        mouth=np.arange(n)
        for i,j in reversed(removed):mouth[i]=mouth[j]
        self.mouth=mouth;self.depth=d[np.arange(n),mouth]
        self.nearhome=d[:,self.gates].min(1)

class Team:
    def __init__(self):
        self.board=None;self.targets={};self.sights={};self.bite={};self.defended=None;self.registered=set()
    def reset(self,s,red,index):
        if index in self.registered:self.__init__()
        self.registered.add(index)
        if self.board is None:
            self.board=Geometry(s,red)
            self.win=(s.get_blue_food() if red else s.get_red_food()).count()-2

class Player(Agent):
    def register_initial_state(self,s):
        self.red=s.is_on_red_team(self.index);self.team.reset(s,self.red,self.index)
        self.b=self.team.board;self.rng=random.Random(389+self.index)
        self.recent=deque(maxlen=15);self.target=-1;self.label='';self.prev=-1
        g=getattr(self,'theta',None) or PARAMS
        self.params={k:np.asarray(v,float) for k,v in g.items()}
        self.groups=self.params['groups']
        self.ogrp=np.array([0,1,2,3,3,0,4,0,5,5,6,6,1,1,1,6,2,2,2,2,2,5,3,3,3,3,3,3,3,3,3,3,0,0,0,0,0,0,0,0,0,0])
        self.mgrp=np.array([3,5,5,5,5,5,4,4,4,1,0,4,6])
        self.memory=np.zeros(12)
    def observation_function(self,s):return s.make_observation(self.index)
    def encode(self,s):

        b=self.b;d=b.dist;idx=b.idx;team=self.team
        i=self.index;red=self.red;mate=(i+2)%4
        p=idx[s.get_agent_position(i)];m=idx[s.get_agent_position(mate)]
        own=s.get_agent_state(i);partner=s.get_agent_state(mate);load=own.num_carrying
        opp=s.get_blue_team_indices() if red else s.get_red_team_indices()
        now=1200-s.data.timeleft;left=s.data.timeleft//4
        if self.prev>=0 and d[p,self.prev]>1:
            self.target=-1;self.label='';self.recent.clear()
        self.recent.append(p)
        acts=np.array([NAMES.index(a) for a in s.get_legal_actions(i)])
        ns=b.moves[p,acts];n=len(b.xy)
        foods=np.array([idx[z] for z in (s.get_blue_food() if red else s.get_red_food()).as_list()],int)
        fdef={idx[z] for z in (s.get_red_food() if red else s.get_blue_food()).as_list()}
        if team.defended is not None:
            for eaten in team.defended-fdef:team.bite[eaten]=now
        team.defended=fdef;team.bite={k:t for k,t in team.bite.items() if now-t<=24}
        caps=np.array([idx[z] for z in (s.get_blue_capsules() if red else s.get_red_capsules())],int)
        enemycarry=0;inv=[];threat=np.full(n,80.);immediate=np.full(n,80.)
        timer=min(s.get_agent_state(j).scared_timer for j in opp)
        for j in opp:
            o=s.get_agent_state(j);xy=s.get_agent_position(j)
            if xy is not None:
                team.sights[j]=(idx[xy],now,o.is_pacman)
            elif j in team.sights and team.sights[j][2]!=o.is_pacman:
                del team.sights[j]
            k,t,flag=team.sights.get(j,(-1,-1000,False));age=(now-t)/4
            if o.is_pacman:enemycarry+=o.num_carrying
            if k<0 or age>9:continue
            if o.is_pacman:
                inv.append((k,o.num_carrying,age))
            else:
                # Stale sightings fade instead of freezing an opponent at its last known tile.
                eta=np.maximum(d[k],o.scared_timer)+age*1.4
                threat=np.minimum(threat,eta)
                if age<=1:immediate=np.minimum(immediate,eta)
        if any(s.get_agent_state(j).is_pacman for j in opp):
            for k,t in team.bite.items():
                if not any(d[k,v]<4 for v,_,_ in inv):
                    inv.append((k,enemycarry,(now-t)/4+1))
        close=float(threat[p]); sign=1 if red else -1
        win=b.nearhome[p];needed=team.win-own.num_returned-partner.num_returned
        prev_m=team.targets.get(mate,(-1,'',-1))
        # Each row is a public point of interest, not a prescribed action. The values
        # of points, legal edges and movement features are fitted, not coded here.
        ctx=np.array([1,load>0,min(load,10)/10,b.home[p],bool(inv),
            clip((7-close)/7,0,1),min(timer,30)/30,clip((left-40)/150,-1,1),
            clip(sign*s.get_score()/15,-1,1),b.home[m],min(1,enemycarry/8),i>=2],float)
        ids=[];kinds=[];features=[]
        def token(z,kind,extra):
            row=np.zeros(42)
            row[('food','caps','bank','chase','cover','idle').index(kind)]=1.
            row[6]=int(z==self.target and kind==self.label)
            for col,value in extra:row[col]=value
            row[36]=clip(float(d[p,z])/20,0,2)
            row[37]=min(1,float(d[m,z])/12)
            row[38]=min(1,float(b.nearhome[z])/15)
            row[39]=min(1,float(b.depth[z])/8)
            row[40]=min(1,float(threat[z])/12)
            row[41]=int(b.home[z])
            ids.append(z);kinds.append(kind);features.append(row)
        if len(foods):
            density=np.minimum(4,(d[np.ix_(foods,foods)]<=3).sum(1)-1)
            risk=np.maximum(0,4-np.maximum(0,threat[foods]-np.minimum(5.,d[p,foods]*.5)))
            trap=np.minimum(14,np.maximum(0,b.depth[foods]*2+2-np.maximum(0,threat[b.mouth[foods]]-d[p,b.mouth[foods]]*.45)))
            reserved=np.zeros(len(foods))
            if prev_m[1] in ('food','caps') and now-prev_m[2]<12:
                reserved=np.maximum(0,5-d[prev_m[0],foods])*(d[m,foods]<=d[p,foods]+3)
            crowded=np.maximum(0,4-d[m,foods])*(d[m,foods]<d[p,foods])
            for j,z in enumerate(foods):
                token(z,'food',[(7,density[j]),(8,risk[j]),(9,trap[j]),(10,reserved[j]),(11,crowded[j])])
        for z in caps:
            token(z,'caps',[(12,clip((7-close)/6,0,1)),(13,min(load,4)/4),(14,max(0,timer-d[p,z]+3)),
                (15,int(prev_m[1]=='caps' and now-prev_m[2]<12 and z==prev_m[0] and d[m,z]<d[p,z]))])
        if load:
            for z,adj in zip(b.gates,b.otherg):
                token(z,'bank',[(16,load),(17,clip((6-close)/4,0,1)),(18,clip((win+3-timer)/5,0,1)*int(timer>0)),
                    (19,max(0,(load+partner.num_carrying-needed+1))/max(2,needed)),(20,int(load>=needed or left<=win+4)),
                    (21,max(0,3-max(0,threat[adj]-d[p,z]*.45)))])
        for loc,cargo,age in inv:
            # Include both the observed position and its nearest home crossing.
            ext=[(22,min(9,cargo)),(23,age),(24,int(not b.home[p])),(25,load),
                 (26,int(b.home[m] and d[m,loc]+1<d[p,loc])),(27,min(10,own.scared_timer)),
                 (28,int(own.scared_timer>0)),(32,int(own.scared_timer>4))]
            token(loc,'chase',ext)
            g=int(b.gates[np.argmin(d[loc,b.gates])])
            token(g,'cover',ext+[(29,min(4,cargo)),(30,int(d[p,g]>=d[loc,g]+1)),(31,int(not cargo))])
        # All remaining food can be in transit. Offer the crossings even when a
        # frightened defender can see an invader but cannot capture it.
        if not len(foods) and not len(caps) and not load:
            for z in b.gates:token(z,'idle',[])
        ts=np.asarray(ids,int);base=np.asarray(features)
        ordinary=d[np.ix_(ns,ts)].astype(float)
        detour=np.zeros_like(ordinary)
        outside=~b.home[ts]
        if b.home[p] and np.any(outside) and threat.min()<10:
            fee=2.6*np.maximum(0,5-np.maximum(0,threat[b.otherg]-d[p,b.gates]*.45))
            cr=d[np.ix_(ns,b.otherg)][:,:,None]+d[np.ix_(b.otherg,ts[outside])][None,:,:]
            detour[:,outside]=(cr+fee[None,:,None]).min(1)-ordinary[:,outside]
        willcap=np.isin(ns,caps);off=~b.home[ns]
        hazard=np.where(off & ~willcap,immediate[ns],80.)
        capture=np.zeros(len(acts))
        for loc,cargo,age in inv:
            if own.scared_timer:hazard=np.minimum(hazard,np.where(~off,d[loc,ns]+age,80.))
            else:capture+=((ns==loc)&~off)*(age==0)
        recent=list(self.recent)
        move=np.column_stack([capture,hazard<.9,(hazard>=.9)&(hazard<1.9),
            (hazard>=1.9)&(hazard<2.9),(hazard>=2.9)&(hazard<3.9),
            off*~willcap*np.minimum(9,np.maximum(0,2+b.depth[ns]-threat[b.mouth[ns]])),
            [recent[-7:].count(int(q)) for q in ns],[recent.count(int(q)) for q in ns],
            acts==4,willcap*(timer<4),np.isin(ns,foods),off,d[ns,m]<=1])
        return locals()

    def get_action(self,s):
        f=self.encode(s)
        base=f['base'];ctx=f['ctx'];move=f['move'];acts=f['acts']
        g=self.params
        # Context memory, per-object attention, and the final move head are part of
        # one policy. No teacher call, winner/return override, or hard safety choice.
        self.memory=.6*self.memory+.4*ctx
        mod=(self.groups*self.memory).sum(axis=1)
        obj=(base*(g['object']*np.exp(np.clip(mod[self.ogrp],-.9,.9)))).sum(axis=1)
        local=(move*(g['move']*np.exp(np.clip(mod[self.mgrp],-.9,.9)))).sum(axis=1)
        ratings=obj[None,:]+g['edge'][0]*f['ordinary']+g['edge'][1]*f['detour']
        jj=np.argmax(ratings,axis=1);raw=ratings[np.arange(len(acts)),jj]+local
        raw+=np.array([self.rng.random()*.09 for _ in acts])
        ai=int(np.argmax(raw));j=jj[ai]
        self.target=f['ids'][j];self.label=f['kinds'][j];self.prev=f['p']
        self.team.targets[self.index]=(self.target,self.label,f['now'])
        return NAMES[acts[ai]]


def create_team(first_index,second_index,is_red,**kwargs):
    team=Team()
    agents=[Player(first_index),Player(second_index)]
    for ag in agents:ag.team=team
    return agents
