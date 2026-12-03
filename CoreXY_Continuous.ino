/* Arduino Uno / ATmega328P ONLY.
 * Servo uses Timer1; fixed-rate step generation uses Timer2.
 * Timer2 PWM on pins 3/11 and tone() are unavailable with this sketch.
 * Protocol unchanged: 115200 baud, T x y absolute mm, H/L, S, Q.
 * Manual reference: physically center carriage before every reset/connect.
 * POS reports count emitted pulses, not measured/encoder position. No homing.
 */
#include <Servo.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <avr/interrupt.h>
#include <util/atomic.h>

#if !defined(__AVR_ATmega328P__) || F_CPU != 16000000UL
#error "This sketch requires a 16 MHz ATmega328P Arduino Uno (or compatible Nano)."
#endif

const byte A_PUL=2, B_PUL=3, A_DIR=5, B_DIR=6, SERVO_PIN=9;
const bool INVERT_A=false, INVERT_B=false;
const int OPEN_PULSE=115, CLOSE_PULSE=180;
const float BED_X_MM=1500, BED_Y_MM=1500, STEPS_PER_MM=13.5092;
const float START_X_MM=BED_X_MM/2, START_Y_MM=BED_Y_MM/2;
const float MAX_SPEED_MM_S=250;
const float ACCEL_MM_S2=300, DECEL_MM_S2=400, TARGET_GAIN=3;
const float MIN_TRACKING_MM_S=20.0;
const float ARRIVAL_MM=2.0, RESTART_MM=4.0, EDGE_RESERVE_MM=2.0;
const unsigned long WATCHDOG_MS=700, CONTROL_US=5000;
// Timer2: 16 MHz / 8 / 100 = 20 kHz, one interrupt every 50 us.
const uint32_t PHASE_ONE=16777216UL;
const float STEP_TICK_HZ=20000.0;
const float MAX_MOTOR_PPS=6000.0; // > 250*sqrt(2)*6.7546 = 2388.2

Servo motor;
volatile long posA=0,posB=0;
volatile uint32_t incA=0,incB=0,phaseA=0,phaseB=0;
volatile int8_t signA=1,signB=1;
volatile int8_t pendingA=0,pendingB=0;
volatile bool fault=false;
// Bounds in twice-Cartesian-step units; no floating point in the ISR.
long minSum,maxSum,minDiff,maxDiff;
int8_t appliedA=0,appliedB=0;
bool servoOpen=false,active=false;
bool settling=false; // Brake to a stop, then ignore nearby target changes.
float tx=START_X_MM,ty=START_Y_MM,vx=0,vy=0;
unsigned long lastCommand=0,lastControl=0,lastReport=0;
char input[64]; byte used=0; bool overflow=false;
bool configPending=false;

// Direct port access is intentional and requires the Uno pin assignments above.
ISR(TIMER2_COMPA_vect) {
  // Complete low pulses after a full 50 us; count each only once.
  if(pendingA){PORTD |= _BV(PD2);posA+=pendingA;pendingA=0;}
  if(pendingB){PORTD |= _BV(PD3);posB+=pendingB;pendingB=0;}
  if(fault)return;
  int8_t sa=0,sb=0;
  // One tick of direction setup, plus >=50 us HIGH before a reversed pulse.
  if(signA!=appliedA){
    if((signA>0)^INVERT_A)PORTD|=_BV(PD5);else PORTD&=~_BV(PD5);
    appliedA=signA;phaseA=0;
  }else{
    phaseA+=incA;
    if(phaseA>=PHASE_ONE){phaseA-=PHASE_ONE;sa=signA;}
  }
  if(signB!=appliedB){
    if((signB>0)^INVERT_B)PORTD|=_BV(PD6);else PORTD&=~_BV(PD6);
    appliedB=signB;phaseB=0;
  }else{
    phaseB+=incB;
    if(phaseB>=PHASE_ONE){phaseB-=PHASE_ONE;sb=signB;}
  }
  if(!sa&&!sb)return;
  long sum=posA+posB+sa+sb,diff=posA-posB+sa-sb;
  if(sum<minSum||sum>maxSum||diff<minDiff||diff>maxDiff){
    incA=incB=phaseA=phaseB=0;fault=true;return;
  }
  if(sa){PORTD&=~_BV(PD2);pendingA=sa;}
  if(sb){PORTD&=~_BV(PD3);pendingB=sb;}
}

void position(float &x,float &y){
 long a,b;
 ATOMIC_BLOCK(ATOMIC_RESTORESTATE){a=posA;b=posB;}
 x=START_X_MM+((float)a+b)/(2*STEPS_PER_MM);
 y=START_Y_MM+((float)a-b)/(2*STEPS_PER_MM);
}
void halt(){
 ATOMIC_BLOCK(ATOMIC_RESTORESTATE){incA=incB=phaseA=phaseB=0;}
 // A pulse already LOW finishes normally in the ISR (<=50 us).
 active=false;settling=false;vx=vy=0;position(tx,ty);
}
void setRates(float a,float b){
 if(fabs(a)>MAX_MOTOR_PPS||fabs(b)>MAX_MOTOR_PPS){halt();fault=true;return;}
 uint32_t ia=(uint32_t)(fabs(a)*((float)PHASE_ONE/STEP_TICK_HZ));
 uint32_t ib=(uint32_t)(fabs(b)*((float)PHASE_ONE/STEP_TICK_HZ));
 ATOMIC_BLOCK(ATOMIC_RESTORESTATE){
  if(!fault){
   signA=(a>=0)?1:-1;signB=(b>=0)?1:-1;incA=ia;incB=ib;
   if(!ia)phaseA=0;
   if(!ib)phaseB=0;
  }
 }
}
void report(){
 float x,y;position(x,y);
 Serial.print("POS ");Serial.print(x,3);Serial.print(' ');Serial.print(y,3);
 Serial.print(' ');Serial.print(servoOpen?1:0);Serial.print(' ');
 Serial.print(active?1:0);Serial.print(' ');Serial.println(fault?1:0);
}
void config(){
 Serial.print("CFG ");Serial.print(BED_X_MM,3);Serial.print(' ');
 Serial.print(BED_Y_MM,3);Serial.print(' ');Serial.println(STEPS_PER_MM,4);
}
bool parseTarget(char* s,float &x,float &y){
 char* end;double a=strtod(s,&end);if(end==s)return false;
 s=end;double b=strtod(s,&end);if(end==s)return false;
 while(*end==' '||*end=='\t')end++;
 if(*end||!isfinite(a)||!isfinite(b))return false;
 x=a;y=b;return x>=0&&x<=BED_X_MM&&y>=0&&y<=BED_Y_MM;
}
void command(char* s){
 if(!strcmp(s,"Q")){configPending=true;return;}
 if(!strcmp(s,"S")){halt();return;}
 if(!strcmp(s,"L")){halt();servoOpen=false;motor.write(CLOSE_PULSE);return;}
 if(!strcmp(s,"H")){servoOpen=true;motor.write(OPEN_PULSE);return;}
 if(s[0]=='T'&&s[1]==' '){
  float x,y;
  if(!parseTarget(s+2,x,y)||!servoOpen||fault){halt();return;}
  // Leave braking/quantization clearance at the physical software edges.
  float inset=EDGE_RESERVE_MM+MAX_SPEED_MM_S*(CONTROL_US*0.000001f)+ARRIVAL_MM;
  float nextX=fmin(BED_X_MM-inset,fmax(inset,x));
  float nextY=fmin(BED_Y_MM-inset,fmax(inset,y));
  lastCommand=millis();
  float cx,cy;position(cx,cy);
  float ex=nextX-cx,ey=nextY-cy;
  // Ignore repeated target updates while holding/braking near the target.
  if(settling&&sqrt(ex*ex+ey*ey)<=RESTART_MM)return;
  settling=false;tx=nextX;ty=nextY;active=true;
 }
}
void readCommands(){
 for(byte i=0;i<32&&Serial.available();i++){
  char c=Serial.read();
  if(c=='\n'||c=='\r'){
   if(overflow)halt();else if(used){input[used]=0;command(input);}
   used=0;overflow=false;
  }else if(!overflow){if(used<sizeof(input)-1)input[used++]=c;else overflow=true;}
 }
}
float clipped(float value,float low,float high){return fmin(high,fmax(low,value));}
void control(float dt){
 if(!active)return;
 if(fault||!servoOpen){halt();return;}
 float x,y;position(x,y);
 float dx=tx-x,dy=ty-y,d=sqrt(dx*dx+dy*dy),v=sqrt(vx*vx+vy*vy);
 if(d<=ARRIVAL_MM)settling=true;
 if(settling&&v<=DECEL_MM_S2*dt){halt();settling=true;return;}
 // Minimum tracking speed applies only outside arrival/braking mode.
 float wx=0,wy=0;
 if(!settling){
  float trackingSpeed=fmax(MIN_TRACKING_MM_S,TARGET_GAIN*d);
  float speed=fmin(MAX_SPEED_MM_S,fmin(trackingSpeed,sqrt(2*DECEL_MM_S2*d)));
  if(d>0){wx=speed*dx/d;wy=speed*dy/d;}
 }
 // wx/wy=0 while settling: the existing ramp performs deceleration.
 float ax=wx-vx,ay=wy-vy,change=sqrt(ax*ax+ay*ay);
 float rate=(vx*ax+vy*ay<0)?DECEL_MM_S2:ACCEL_MM_S2;
 float limit=rate*dt;
 if(change>limit){ax*=limit/change;ay*=limit/change;}
 vx+=ax;vy+=ay;
 // Per-axis braking envelope. Allocate deceleration to both axes and include
 // reserve + one control-period travel. Hard pulse bounds remain a final guard.
 float edgeA=DECEL_MM_S2*0.70710678f;
 float reserve=EDGE_RESERVE_MM+MAX_SPEED_MM_S*(CONTROL_US*0.000001f);
 float xmin=sqrt(2*edgeA*fmax(0,x-reserve));
 float xmax=sqrt(2*edgeA*fmax(0,BED_X_MM-x-reserve));
 float ymin=sqrt(2*edgeA*fmax(0,y-reserve));
 float ymax=sqrt(2*edgeA*fmax(0,BED_Y_MM-y-reserve));
 vx=clipped(vx,-xmin,xmax);vy=clipped(vy,-ymin,ymax);
 setRates((vx+vy)*STEPS_PER_MM,(vx-vy)*STEPS_PER_MM);
}
void setup(){
 digitalWrite(A_PUL,HIGH);digitalWrite(B_PUL,HIGH);
 pinMode(A_PUL,OUTPUT);pinMode(B_PUL,OUTPUT);pinMode(A_DIR,OUTPUT);pinMode(B_DIR,OUTPUT);
 motor.attach(SERVO_PIN);motor.write(CLOSE_PULSE);
 Serial.begin(115200);
 minSum=(long)ceil(-START_X_MM*2*STEPS_PER_MM);
 maxSum=(long)floor((BED_X_MM-START_X_MM)*2*STEPS_PER_MM);
 minDiff=(long)ceil(-START_Y_MM*2*STEPS_PER_MM);
 maxDiff=(long)floor((BED_Y_MM-START_Y_MM)*2*STEPS_PER_MM);
 ATOMIC_BLOCK(ATOMIC_RESTORESTATE){
  TCCR2A=0;TCCR2B=0;TCNT2=0;OCR2A=99;
  TCCR2A=_BV(WGM21);TCCR2B=_BV(CS21);
  TIFR2=_BV(OCF2A);TIMSK2=_BV(OCIE2A);
 }
 lastControl=micros();
}
void loop(){
 readCommands();
 if(fault&&active)halt();
 if(active&&(unsigned long)(millis()-lastCommand)>WATCHDOG_MS)halt();
 unsigned long now=micros(),elapsed=now-lastControl;
 if(elapsed>=CONTROL_US){
  lastControl=now;
  if(elapsed>50000){halt();fault=true;}
  else control(elapsed*0.000001f);
 }
 // Serial formatting cannot interrupt the timer-driven step schedule.
 if(configPending&&Serial.availableForWrite()>=58){configPending=false;config();}
 if((unsigned long)(millis()-lastReport)>=200&&Serial.availableForWrite()>=58){lastReport=millis();report();}
}
