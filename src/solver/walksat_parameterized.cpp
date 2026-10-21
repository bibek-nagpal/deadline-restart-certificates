// Small auditable WalkSAT/SKC-style solver. No internal restarts.
// Uniform unsatisfied clause; prefer zero-break variables, otherwise explicit rational noise
// chooses a uniform clause variable, else a uniform minimum-break variable.
// Time unit: one initialization tick plus one tick per flip (not seconds).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace std;
// Explicit rational noise; 1/2 preserves every original RNG decision.
static uint64_t noise_num=1, noise_den=2;

struct Random {
    uint64_t state;
    uint64_t next() {
        uint64_t z=(state+=0x9e3779b97f4a7c15ULL);
        z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
        z=(z^(z>>27))*0x94d049bb133111ebULL;
        return z^(z>>31);
    }
    uint64_t bounded(uint64_t n) {
        uint64_t threshold=-n%n;
        for (;;) { auto r=next(); if(r>=threshold) return r%n; }
    }
};

struct Formula {
    int n=0; vector<vector<int>> clauses,occ;
    explicit Formula(const string& path) {
        ifstream file(path); if(!file) throw runtime_error("Cannot read CNF");
        string line; vector<int> clause; int expected=0;
        while(getline(file,line)) {
            if(line.empty()||line[0]=='c'||line[0]=='%'||line[0]=='0') continue;
            if(line[0]=='p') {string a,b;istringstream in(line);in>>a>>b>>n>>expected;continue;}
            istringstream in(line); int lit;
            while(in>>lit) {
                if(lit) clause.push_back(lit);
                else { if(clause.size()!=3) throw runtime_error("Expected 3-CNF");
                    for(int i=0;i<3;i++) for(int j=0;j<i;j++)
                        if(abs(clause[i])==abs(clause[j])) throw runtime_error("Repeated clause variable");
                    clauses.push_back(clause); clause.clear(); }
            }
        }
        if(!clause.empty()||int(clauses.size())!=expected||n<=0) throw runtime_error("Invalid CNF header");
        occ.resize(n+1);
        for(int i=0;i<int(clauses.size());i++) for(int lit:clauses[i]) {
            if(abs(lit)>n) throw runtime_error("Variable outside header");
            occ[abs(lit)].push_back(i);
        }
    }
    bool satisfied(const vector<int>& assignment) const {
        for(const auto& clause:clauses) {
            bool ok=false;for(int lit:clause) ok|=(assignment[abs(lit)]==(lit>0));
            if(!ok) return false;
        }
        return true;
    }
};

struct Outcome {bool solved;int ticks;};
Outcome solve(const Formula& f,int cap,uint64_t seed) {
    Random rng{seed}; vector<int> assignment(f.n+1),sat(f.clauses.size()),bad,pos(f.clauses.size(),-1);
    for(int v=1;v<=f.n;v++) assignment[v]=int(rng.bounded(2));
    for(int c=0;c<int(f.clauses.size());c++) {
        for(int lit:f.clauses[c]) sat[c]+=(assignment[abs(lit)]==(lit>0));
        if(!sat[c]) {pos[c]=int(bad.size());bad.push_back(c);}
    }
    for(int ticks=1;;ticks++) {
        if(bad.empty()) {
            // Independent whole-formula check catches incremental-state errors.
            if(!f.satisfied(assignment)) throw runtime_error("Invalid solution");
            return {true,ticks};
        }
        if(ticks==cap) return {false,cap};
        const auto& clause=f.clauses[bad[rng.bounded(bad.size())]];
        vector<int> zero,best;int minbreak=int(f.clauses.size())+1;
        for(int lit:clause) {
            int v=abs(lit),breaks=0;
            for(int c:f.occ[v]) if(sat[c]==1)
                for(int old:f.clauses[c]) if(abs(old)==v && assignment[v]==(old>0)) breaks++;
            if(!breaks) zero.push_back(v);
            if(breaks<minbreak) {minbreak=breaks;best.clear();}
            if(breaks==minbreak) best.push_back(v);
        }
        int v;
        if(!zero.empty()) v=zero[rng.bounded(zero.size())];
        else if(rng.bounded(noise_den)>=noise_den-noise_num) v=abs(clause[rng.bounded(3)]);
        else v=best[rng.bounded(best.size())];
        assignment[v]^=1;
        for(int c:f.occ[v]) {
            int before=sat[c],after=0;
            for(int lit:f.clauses[c]) after+=(assignment[abs(lit)]==(lit>0));
            sat[c]=after;
            if(before && !after) {pos[c]=int(bad.size());bad.push_back(c);}
            else if(!before && after) {
                int at=pos[c],last=bad.back();bad[at]=last;pos[last]=at;bad.pop_back();pos[c]=-1;
            }
        }
    }
}

int main(int argc,char** argv) {
    try {
        if(argc!=10) {cerr<<"instance runs deadline overhead cutoff seed_start output.csv noise_numerator noise_denominator\n";return 2;}
        noise_num=stoull(argv[8]); noise_den=stoull(argv[9]);
        if(!noise_den || noise_num>noise_den) throw runtime_error("Invalid noise fraction");
        Formula f(argv[1]);int runs=stoi(argv[2]),deadline=stoi(argv[3]),overhead=stoi(argv[4]),cutoff=stoi(argv[5]);
        uint64_t first=stoull(argv[6]); ofstream out(argv[7]);
        if(!out||runs<1||deadline<1||overhead<0||cutoff<1) throw runtime_error("Invalid parameters");
        out<<"seed,success,cost_ticks,attempts,last_attempt_ticks,wall_nanoseconds\n";
        for(int i=0;i<runs;i++) {
            uint64_t seed=first+i;int remaining=deadline,cost=0,attempts=0,last=0;bool success=false;
            auto start=chrono::steady_clock::now();
            while(remaining>0) {
                int cap=remaining>cutoff+overhead ? cutoff:remaining;
                auto r=solve(f,cap,seed*128+attempts);attempts++;last=r.ticks;cost+=r.ticks;remaining-=r.ticks;
                if(r.solved) {success=true;break;}
                if(!remaining) break;
                cost+=overhead;remaining-=overhead;
            }
            if(cost>deadline) throw runtime_error("Budget overflow");
            auto elapsed=chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now()-start).count();
            out<<seed<<','<<success<<','<<cost<<','<<attempts<<','<<last<<','<<elapsed<<'\n';
        }
    } catch(const exception& e) {cerr<<e.what()<<'\n';return 1;}
}
